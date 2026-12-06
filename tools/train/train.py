#!/usr/bin/env python3
"""Train the tip model, select by the validation block, export ONNX and a manifest."""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as data  # noqa: E402
from model import TipNet  # noqa: E402


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, sampler, seed):
        self.sampler, self.seed = sampler, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((self.seed, info.id if info else 0))
        while True:
            image, tip, contact = self.sampler.sample(rng)
            yield (torch.from_numpy(image.transpose(2, 0, 1).copy()), *map(torch.from_numpy, data.encode(tip, contact)))


def loss_function(heat, offset, contact, truth, truth_offset, mask, truth_contact, contact_mask):
    heat = heat.clamp(1e-5, 1 - 1e-5)
    positive = (truth > 0.999).float()
    focal = -(positive * (1 - heat) ** 2 * heat.log()
              + (1 - positive) * (1 - truth) ** 4 * heat ** 2 * (1 - heat).log()).sum()
    count = positive.sum().clamp(min=1)
    loss = focal / count + (mask * (offset - truth_offset).abs()).sum() / count
    contact_count = contact_mask.sum()
    if contact_count > 0:
        c = contact.clamp(1e-5, 1 - 1e-5)
        bce = -(truth_contact * c.log() + (1 - truth_contact) * (1 - c).log())
        loss = loss + (contact_mask * bce).sum() / contact_count
    return loss


@torch.no_grad()
def detect(model, image):
    """Best tip over a half-resolution region: (score, x, y) in region pixels."""
    device = next(model.parameters()).device
    h, w = (image.shape[0] // 8) * 8, (image.shape[1] // 8) * 8
    tensor = torch.from_numpy(image[:h, :w].transpose(2, 0, 1).copy()).float().to(device)[None] / 255
    heat, offset, _ = model(tensor)
    index = int(heat.flatten().argmax())
    y, x = divmod(index, heat.shape[3])
    return (float(heat.flatten()[index]), (x + float(offset[0, 0, y, x])) * data.STRIDE,
            (y + float(offset[0, 1, y, x])) * data.STRIDE)


# Paper area of the reference clip in half-resolution pixels, used only for offline scoring.
REGION = (280, 60, 400, 344)


def score(model, frames, annotations, split):
    errors, scores, hidden = [], [], []
    x0, y0, w, h = REGION
    for record in annotations:
        if not data.in_ranges(record['sequence'], data.SPLITS[split]):
            continue
        visibility = record.get('visibility')
        if visibility is None:
            continue
        value, x, y = detect(model, frames[record['sequence']][y0:y0 + h, x0:x0 + w])
        if visibility == 'visible':
            tip = record['tip_image']
            errors.append(math.dist(((x + x0) / data.SCALE, (y + y0) / data.SCALE), tip))
            scores.append(value)
        else:
            hidden.append(value)
    return np.array(errors), np.array(scores), np.array(hidden)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--extra-video', default=None)
    parser.add_argument('--extra-annotations', default=None)
    parser.add_argument('--output', default='models/tipnet.onnx')
    parser.add_argument('--iterations', type=int, default=6000)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    annotations = data.load_annotations(args.annotations, video_path=args.video)
    wanted = {r['sequence'] for r in annotations}
    for a, b in data.NEGATIVE_RANGES:
        wanted.update(range(a, b + 1))
    frames = data.load_frames(args.video, wanted)
    sampler = data.Sampler(frames, annotations)
    if args.extra_video and args.extra_annotations:
        extra_ann = data.load_annotations(args.extra_annotations, video_path=args.extra_video)
        extra_wanted = {r['sequence'] for r in extra_ann}
        extra_frames = data.load_frames(args.extra_video, extra_wanted)
        for r in extra_ann:
            if r.get('visibility') == 'visible' and r['sequence'] in extra_frames:
                sampler.positives.append(
                    (extra_frames[r['sequence']], np.array(r['tip_image']) * data.SCALE, r.get('contact'))
                )
            elif r.get('visibility') == 'absent' and r['sequence'] in extra_frames:
                sampler.negatives.append(extra_frames[r['sequence']])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    num_workers = min(4, os.cpu_count() or 2)
    loader = torch.utils.data.DataLoader(
        Stream(sampler, args.seed),
        batch_size=48,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(num_workers > 0),
    )
    model = TipNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=args.iterations)
    best, best_state = None, None
    for step, (images, heat, offset, mask, truth_contact, contact_mask) in enumerate(loader, 1):
        model.train()
        images = images.to(device).float() / 255
        heat, offset, mask = heat.to(device), offset.to(device), mask.to(device)
        truth_contact, contact_mask = truth_contact.to(device), contact_mask.to(device)
        loss = loss_function(*model(images), heat, offset, mask, truth_contact, contact_mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == args.iterations:
            model.eval()
            errors, scores, _ = score(model, frames, annotations, 'val')
            key = (int((errors <= 15).sum()), -float(np.median(errors)))
            print(f'step {step} loss {loss.item():.3f} val within15={key[0]}/{len(errors)} '
                  f'median={np.median(errors):.1f}px score={np.median(scores):.2f}', flush=True)
            if best is None or key > best:
                best, best_state = key, {k: v.clone() for k, v in model.state_dict().items()}
        if step >= args.iterations:
            break
    model.load_state_dict(best_state)
    model.eval()
    report = {}
    for split in ('train', 'val', 'test'):
        errors, scores, hidden = score(model, frames, annotations, split)
        report[split] = {'visible': len(errors), 'median_px': float(np.median(errors)),
                         'p90_px': float(np.percentile(errors, 90)), 'within_15px': int((errors <= 15).sum()),
                         'scores_visible': [round(float(v), 3) for v in sorted(scores)],
                         'errors_by_score': [round(float(e)) for e in errors[np.argsort(scores)]],
                         'scores_hidden': [round(float(v), 3) for v in hidden]}
    model_cpu = model.to('cpu').eval()
    torch.onnx.export(model_cpu, (torch.zeros(1, 3, 128, 128),), args.output, input_names=['image'],
                      output_names=['heat', 'offset', 'contact'], opset_version=18, dynamo=False,
                      dynamic_axes={n: {2: 'h', 3: 'w'} for n in ('image', 'heat', 'offset', 'contact')})
    def digest(path):
        with open(path, 'rb') as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    manifest = {'model_sha256': digest(args.output), 'annotations_sha256': digest(args.annotations),
                'seed': args.seed, 'iterations': args.iterations, 'splits': data.SPLITS,
                'parameters': sum(p.numel() for p in model.parameters()), 'metrics': report}
    with open(os.path.splitext(args.output)[0] + '.json', 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=1)
    print(json.dumps({k: {m: v[m] for m in ('visible', 'median_px', 'p90_px', 'within_15px', 'scores_hidden')}
                      for k, v in report.items()}))


if __name__ == '__main__':
    main()
