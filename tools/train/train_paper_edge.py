#!/usr/bin/env python3
"""Train the synthetic first iteration of PaperEdgeNet.

This is deliberately a scaffold for the counterfactual benchmark, not evidence of production
readiness.  A model trained only here must not replace the classical validator until it also wins
on real held-out video and the C++ regression corpus.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_edge_dataset as data  # noqa: E402
from paper_edge_model import PaperEdgeNet  # noqa: E402


def digest(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def make_batch(families, batch, seed):
    rng = np.random.default_rng(seed)
    records = []
    for index in range(batch):
        family = families[int(rng.integers(len(families)))]
        records.append(data.sample(int(rng.integers(1 << 62)), family))
    return data.encode_batch(records)


def evaluate(model, families, count, seed, device, threshold=0.5):
    model.eval()
    offset_correct = 0
    positives = negatives = 0
    positive_found = positive_usable = false_accept = 0
    ambiguous = ambiguous_rejected = 0
    confidence_sum = correct_sum = 0
    with torch.no_grad():
        for index in range(count):
            family = families[index % len(families)]
            record = data.sample(seed + index * 7919, family)
            image, truth_offset, truth_edge, truth_valid = data.encode_batch([record])
            logits, edge, valid = model(torch.from_numpy(image).to(device))
            predicted_edge = float(edge[0, 0]) >= threshold
            predicted_valid = float(valid[0, 0]) >= threshold
            accepted = predicted_edge and predicted_valid
            correct = predicted_edge == bool(truth_edge[0])
            confidence = float(edge[0, 0]) if bool(truth_edge[0]) else 1.0 - float(edge[0, 0])
            confidence_sum += confidence
            correct_sum += float(correct)
            if truth_valid[0] < 0.5:
                ambiguous += 1
                ambiguous_rejected += float(not predicted_valid)
                continue
            if truth_edge[0] > 0.5:
                positives += 1
                positive_found += float(predicted_edge)
                positive_usable += float(accepted)
                offset_correct += float(int(logits.argmax(dim=1)[0]) == int(truth_offset[0]))
            else:
                negatives += 1
                false_accept += float(accepted)
    def ratio(part, whole):
        return round(part / whole, 4) if whole else None

    accuracy = correct_sum / max(1, count)
    confidence = confidence_sum / max(1, count)
    return {
        'samples': count,
        'positives': positives,
        'negatives': negatives,
        'ambiguous': ambiguous,
        'positive_edge_recall': ratio(positive_found, positives),
        'positive_usable_recall': ratio(positive_usable, positives),
        'negative_false_accept_rate': ratio(false_accept, negatives),
        'offset_exact_rate_when_positive': ratio(offset_correct, positives),
        'ambiguous_validity_rejection': ratio(ambiguous_rejected, ambiguous),
        'mean_confidence': round(confidence, 4),
        'mean_accuracy': round(accuracy, 4),
        'calibration_gap': round(confidence - accuracy, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='models/paperedgenet.onnx')
    parser.add_argument('--iterations', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--holdout-family', action='append', default=[])
    parser.add_argument('--eval-samples', type=int, default=512)
    args = parser.parse_args()

    train_families, holdout_families = data.split_families(args.holdout_family)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PaperEdgeNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=args.iterations)
    best = None
    best_state = None
    for step in range(1, args.iterations + 1):
        image, offset, edge, valid = make_batch(train_families, args.batch, args.seed + step)
        image = torch.from_numpy(image).to(device)
        offset = torch.from_numpy(offset).to(device)
        edge = torch.from_numpy(edge).to(device)
        valid = torch.from_numpy(valid).to(device)
        logits, edge_prob, valid_prob = model(image)
        positive_mask = edge * valid
        location = torch.nn.functional.cross_entropy(logits, offset, reduction='none')
        location = (location * positive_mask).sum() / positive_mask.sum().clamp(min=1.0)
        edge_loss = torch.nn.functional.binary_cross_entropy(
            edge_prob.squeeze(1).clamp(1e-5, 1 - 1e-5), edge, weight=valid)
        valid_loss = torch.nn.functional.binary_cross_entropy(
            valid_prob.squeeze(1).clamp(1e-5, 1 - 1e-5), valid)
        loss = location * 2.0 + edge_loss + valid_loss * 2.0
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == args.iterations:
            metrics = evaluate(model, train_families, 192, args.seed + 100000 + step, device)
            model.train()
            false_accept_rate = metrics['negative_false_accept_rate']
            key = (-(1.0 if false_accept_rate is None else false_accept_rate),
                   metrics['positive_usable_recall'] or 0.0,
                   metrics['ambiguous_validity_rejection'] or 0.0,
                   metrics['offset_exact_rate_when_positive'] or 0.0)
            print(f'step {step} loss {loss.item():.3f} train {metrics}', flush=True)
            if best is None or key > best:
                best = key
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    evaluation_families = holdout_families or train_families
    holdout_metrics = evaluate(model, evaluation_families, args.eval_samples, args.seed + 900000, device)
    model_cpu = model.to('cpu').eval()
    torch.onnx.export(model_cpu, (torch.zeros(1, 3, data.HEIGHT, data.WIDTH),), args.output,
                      input_names=['strip'], output_names=['offset_logits', 'edge', 'valid'],
                      opset_version=18, dynamo=False)
    manifest = {
        'model_sha256': digest(args.output),
        'arch': 'paper_edge_strip_v1',
        'parameters': sum(p.numel() for p in model_cpu.parameters()),
        'seed': args.seed,
        'iterations': args.iterations,
        'batch': args.batch,
        'input': {'strip': [1, 3, data.HEIGHT, data.WIDTH]},
        'smoke_input_shapes': {'strip': [1, 3, data.HEIGHT, data.WIDTH]},
        'train_families': train_families,
        'holdout_families': holdout_families,
        'validation_domain': 'synthetic_family_holdout' if holdout_families else 'synthetic_unseen_seeds_only',
        'production_promotion': False,
        'metrics': {'synthetic_holdout': holdout_metrics},
    }
    manifest_path = os.path.splitext(args.output)[0] + '.json'
    with open(manifest_path, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=1)
    print(json.dumps({'synthetic_holdout': holdout_metrics, 'parameters': manifest['parameters']}))


if __name__ == '__main__':
    main()
