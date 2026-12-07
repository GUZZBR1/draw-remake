#!/usr/bin/env python3
"""Train the tip model, select by the validation blocks, export ONNX and a manifest.

Every recording is a clip. `--holdout` names clips that are measured but never trained on: it is the
only honest answer to "does it work on a recording it has not seen".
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
import dataset as data  # noqa: E402
from model import RoiTipNet, TipNet  # noqa: E402

DETECTION_SCORE = 0.50  # aligned with ModelPenTrackerConfig::min_score in C++ runtime


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, sampler, seed):
        self.sampler, self.seed = sampler, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((self.seed, info.id if info else 0))
        while True:
            image, tip, contact = self.sampler.sample(rng)
            yield (torch.from_numpy(image.transpose(2, 0, 1).copy()), *map(torch.from_numpy, data.encode(tip, contact)))


class RoiStream(torch.utils.data.IterableDataset):
    def __init__(self, sampler, seed):
        self.sampler, self.seed = sampler, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((self.seed, info.id if info else 0))
        while True:
            image, tip, contact = self.sampler.sample(rng)
            present = 1.0 if tip is not None else 0.0
            tx = float(tip[0]) / data.CROP if tip is not None else 0.5
            ty = float(tip[1]) / data.CROP if tip is not None else 0.5
            c_val = float(contact) if contact is not None else 0.0
            c_mask = 1.0 if contact is not None else 0.0
            yield (torch.from_numpy(image.transpose(2, 0, 1).copy()),
                   torch.tensor(tx, dtype=torch.float32),
                   torch.tensor(ty, dtype=torch.float32),
                   torch.tensor(present, dtype=torch.float32),
                   torch.tensor(c_val, dtype=torch.float32),
                   torch.tensor(c_mask, dtype=torch.float32))


def roi_loss_function(xy, pres, cont, tx, ty, present, c_val, c_mask):
    pos_cnt = present.sum().clamp(min=1.0)
    loc = (present * ((xy[:, 0] - tx).abs() + (xy[:, 1] - ty).abs())).sum() / pos_cnt * 10.0
    p = pres.squeeze(1).clamp(1e-5, 1 - 1e-5)
    pres_loss = -(present * p.log() + (1 - present) * (1 - p).log()).mean()
    c_cnt = c_mask.sum()
    if c_cnt > 0:
        c = cont.squeeze(1).clamp(1e-5, 1 - 1e-5)
        cont_loss = -(c_mask * (c_val * c.log() + (1 - c_val) * (1 - c).log())).sum() / c_cnt
    else:
        cont_loss = 0.0
    return loc + pres_loss + cont_loss


@torch.no_grad()
def detect_roi(model, roi, before=None):
    device = next(model.parameters()).device
    if before is not None:
        roi = np.concatenate([before, roi], axis=2)
    tensor = torch.from_numpy(roi.transpose(2, 0, 1).copy()).float().to(device)[None] / 255
    xy, pres, cont = model(tensor)
    return float(pres[0, 0]), float(xy[0, 0]) * roi.shape[1], float(xy[0, 1]) * roi.shape[0], float(cont[0, 0])


def score_roi(model, clip, split, seed=42, temporal=False):
    rng = np.random.default_rng(seed)
    errors, scores, hidden, frames = [], [], [], []
    for record in clip.block(split):
        visibility = record.get('visibility')
        if visibility is None:
            continue
        img = clip.frames[record['sequence']]
        prev = clip.prev.get(record['sequence']) if temporal else None
        if visibility == 'visible':
            tx, ty = record['tip_image']
            jx, jy = rng.uniform(-24, 24, 2)
            x0 = max(0, min(img.shape[1] - data.CROP, int(round(tx + jx)) - data.CROP // 2))
            y0 = max(0, min(img.shape[0] - data.CROP, int(round(ty + jy)) - data.CROP // 2))
            value, px, py, cp = detect_roi(model, img[y0:y0 + data.CROP, x0:x0 + data.CROP],
                                           None if prev is None else prev[y0:y0 + data.CROP, x0:x0 + data.CROP])
            err = math.dist((x0 + px, y0 + py), (tx, ty))
            errors.append(err)
            scores.append(value)
            frame = {'sequence': record['sequence'], 'visibility': visibility, 'score': round(value, 4),
                     'contact_probability': round(cp, 4), 'error_px': round(err, 3),
                     'x': round(x0 + px, 2), 'y': round(y0 + py, 2)}
        else:
            x0 = max(0, img.shape[1] // 2 - data.CROP // 2)
            y0 = max(0, img.shape[0] // 2 - data.CROP // 2)
            value, _, _, cp = detect_roi(model, img[y0:y0 + data.CROP, x0:x0 + data.CROP],
                                         None if prev is None else prev[y0:y0 + data.CROP, x0:x0 + data.CROP])
            hidden.append(value)
            frame = {'sequence': record['sequence'], 'visibility': visibility, 'score': round(value, 4),
                     'contact_probability': round(cp, 4)}
        if record.get('contact') in ('touch', 'hover'):
            frame['contact'] = record['contact']
        frames.append(frame)
    return np.array(errors), np.array(scores), np.array(hidden), frames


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
    heat, offset, contact = model(tensor)
    index = int(heat.flatten().argmax())
    y, x = divmod(index, heat.shape[3])
    return (float(heat.flatten()[index]), (x + float(offset[0, 0, y, x])) * data.STRIDE,
            (y + float(offset[0, 1, y, x])) * data.STRIDE, float(contact.flatten()[index]))


@torch.no_grad()
def mine(model, sampler, floor=0.3, radius=8.0):
    """Wrong peaks of the model on its own training frames: a peak above `floor` farther than `radius`
    model pixels from the labelled tip (or anywhere on a tip-free frame) is a hard negative."""
    device = next(model.parameters()).device
    hard = []
    for domain in sampler.domains:
        x0, y0, w, h = (int(v) for v in domain.region)
        for image, tip, contact in [*domain.positives, *((f, None, None) for f in domain.negatives)]:
            crop = image[y0:y0 + h, x0:x0 + w]
            h8, w8 = (crop.shape[0] // 8) * 8, (crop.shape[1] // 8) * 8
            tensor = torch.from_numpy(crop[:h8, :w8].transpose(2, 0, 1).copy()).float().to(device)[None] / 255
            heat = model(tensor)[0][0, 0].cpu().numpy().copy()
            for _ in range(3):
                y, x = np.unravel_index(heat.argmax(), heat.shape)
                if heat[y, x] < floor:
                    break
                peak = np.array([x0 + (x + 0.5) * data.STRIDE, y0 + (y + 0.5) * data.STRIDE])
                if tip is None or np.linalg.norm(peak - tip) > radius:
                    hard.append((image, tip, peak, contact))
                heat[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = 0
    return hard


def crop_of(clip, sequence):
    x0, y0, w, h = (int(v) for v in clip.region)
    return clip.frames[sequence][y0:y0 + h, x0:x0 + w], x0, y0


def score(model, clip, split, transform=None):
    """Tip error in full-resolution pixels on visible frames, plus the scores on hidden ones."""
    errors, scores, hidden, frames = [], [], [], []
    for record in clip.block(split):
        visibility = record.get('visibility')
        if visibility is None:
            continue
        image, x0, y0 = crop_of(clip, record['sequence'])
        if transform is not None:
            image = transform(image)
        value, x, y, contact_probability = detect(model, image)
        frame = {'sequence': record['sequence'], 'visibility': visibility, 'score': round(value, 4),
                 'contact_probability': round(contact_probability, 4)}
        if record.get('contact') in ('touch', 'hover'):
            frame['contact'] = record['contact']
        if visibility == 'visible':
            error = math.dist(((x + x0) / data.SCALE, (y + y0) / data.SCALE), record['tip_image'])
            errors.append(error)
            scores.append(value)
            frame.update(error_px=round(error, 3), x=round((x + x0) / data.SCALE, 2),
                         y=round((y + y0) / data.SCALE, 2))
        else:
            hidden.append(value)
        frames.append(frame)
    return np.array(errors), np.array(scores), np.array(hidden), frames


def summarize(errors, scores, hidden, frames=None, min_score=DETECTION_SCORE):
    out = {'visible': len(errors), 'hidden': len(hidden),
           'scores_hidden': [round(float(v), 3) for v in hidden]}
    if len(errors):
        found = int((scores >= min_score).sum())
        usable = int(((errors <= 15) & (scores >= min_score)).sum())
        out.update(median_px=float(np.median(errors)), p90_px=float(np.percentile(errors, 90)),
                   usable_within_15px=usable,
                   usable_recall=round(usable / len(errors), 4),
                   loss_rate=round((len(errors) - found) / len(errors), 4),
                   found=found,
                   within_15px_when_found=usable,
                   diagnostic_argmax_within_15px=int((errors <= 15).sum()),
                   within_15px=int((errors <= 15).sum()))
    if frames is not None:
        labelled = [f for f in frames if f['visibility'] == 'visible' and f.get('contact') in ('touch', 'hover')]
        if labelled:
            out['contact'] = {
                'tp': sum(f['contact'] == 'touch' and f['contact_probability'] >= 0.5 for f in labelled),
                'fn': sum(f['contact'] == 'touch' and f['contact_probability'] < 0.5 for f in labelled),
                'fp': sum(f['contact'] == 'hover' and f['contact_probability'] >= 0.5 for f in labelled),
                'tn': sum(f['contact'] == 'hover' and f['contact_probability'] < 0.5 for f in labelled),
            }
        out['frames'] = frames
    return out


def selection_key(errors, scores, step, min_score=DETECTION_SCORE):
    """Rank validation checkpoints by runtime-usable recall (score >= min_score and error <= 15px)."""
    if not len(errors):
        return (0, 0, 0.0, step)
    usable = int(((errors <= 15) & (scores >= min_score)).sum())
    found = int((scores >= min_score).sum())
    return (usable, found, -float(np.median(errors)), step)


def validate_min_score(value):
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f'--min-score deve estar em [0, 1] e ser finito, recebeu {value!r}')
    return float(value)


def load_initial_checkpoint(path, holdout_names, allow_unknown_provenance=False,
                            holdout_video_sha256=(), holdout_annotations_sha256=()):
    """Load checkpoint state_dict and verify it never trained on any current holdout clip."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(payload, dict) and 'state_dict' in payload and 'provenance' in payload:
        provenance = payload['provenance']
        trained_names = set(provenance.get('trained_clips', []))
        trained_vid = set(provenance.get('trained_video_sha256', []))
        trained_ann = set(provenance.get('trained_annotations_sha256', []))
        overlap_names = sorted(trained_names & set(holdout_names))
        overlap_vid = sorted(trained_vid & set(holdout_video_sha256))
        overlap_ann = sorted(trained_ann & set(holdout_annotations_sha256))
        if overlap_names or overlap_vid or overlap_ann:
            raise ValueError(
                f'checkpoint {path} contaminado: sobreposição com holdout '
                f'(clips={overlap_names}, video_sha256={overlap_vid}, annotations_sha256={overlap_ann})'
            )
        trained_clips_list = provenance.get('trained_clips', [])
        trained_vid_list = provenance.get('trained_video_sha256')
        trained_ann_list = provenance.get('trained_annotations_sha256')
        # Cumulative hashes are sets; identical file contents can yield fewer hashes than clip names.
        has_cumulative_hashes = (
            isinstance(trained_clips_list, list)
            and isinstance(trained_vid_list, list)
            and isinstance(trained_ann_list, list)
            and all(isinstance(value, str) and value for value in trained_vid_list)
            and all(isinstance(value, str) and value for value in trained_ann_list)
            and len(set(trained_vid_list)) <= len(trained_names)
            and len(set(trained_ann_list)) <= len(trained_names)
            and (not trained_names or (bool(trained_vid_list) and bool(trained_ann_list)))
        )
        parent_status = provenance.get('parent_provenance_status', 'none')
        if parent_status == 'unknown' or not has_cumulative_hashes:
            if not allow_unknown_provenance:
                raise ValueError(
                    f'checkpoint {path} tem linhagem desconhecida ou incompleta; '
                    'use --allow-unknown-provenance apenas se tiver certeza de que não contém clips de holdout'
                )
            return payload['state_dict'], 'unknown', provenance
        return payload['state_dict'], 'verified', provenance
    if not allow_unknown_provenance:
        raise ValueError(
            f'checkpoint {path} não tem manifesto de proveniência; '
            'use --allow-unknown-provenance apenas se tiver certeza de que não contém clips de holdout'
        )
    return payload, 'unknown', None


def false_alarms(model, clip, min_score=DETECTION_SCORE):
    """Scores on frames certified to hold no instrument: any score above the threshold is a ghost tip."""
    values = [detect(model, crop_of(clip, i)[0])[0] for i in clip.negative_eval_sequences]
    if not values:
        return None
    return {'frames': len(values), 'max_score': round(max(values), 3),
            'above_threshold': int(sum(v >= min_score for v in values))}


def summarize_probe(errors, scores, min_score=DETECTION_SCORE):
    errors, scores = np.array(errors), np.array(scores)
    return {'samples': len(errors), 'within_15px': int((errors <= 15).sum()),
            'median_px': float(np.median(errors)), 'found': int((scores >= min_score).sum())}


def synthetic_probe(model, clip, count=48, seed=11, min_score=DETECTION_SCORE):
    """Exact-truth check on pen-free backgrounds, with the same synthetic geometry in every exposure."""
    if not clip.negatives('eval'):
        return None
    base = data.synthetic_samples(clip, count, seed, gain=1.0)
    probes = {}
    rng = np.random.default_rng(seed + 1000)
    variants = [('augmented', None), ('gain_0.2', 0.2), ('gain_0.5', 0.5), ('gain_1.0', 1.0), ('gain_1.4', 1.4)]
    for name, gain in variants:
        errors, scores = [], []
        for image, target in base:
            if gain is None:
                image = data.photometric(image, rng)
            elif gain != 1.0:
                image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            value, x, y, _ = detect(model, image)
            errors.append(math.dist((x, y), target) / data.SCALE)
            scores.append(value)
        probes[name] = summarize_probe(errors, scores, min_score=min_score)
    return probes


def exposure_probe(model, clip, gains=(0.2, 0.5, 1.0, 1.4), min_score=DETECTION_SCORE):
    """Real annotated tips under controlled gain; isolates exposure from ink/pose variation."""
    out = {}
    for gain in gains:
        def transform(image, gain=gain):
            return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        errors, scores, hidden, _ = score(model, clip, 'test', transform=transform)
        if len(errors):
            out[f'gain_{gain:g}'] = summarize(errors, scores, hidden, min_score=min_score)
    return out or None


def pooled_validation(model, clips):
    pieces = [score(model, clip, 'val') for clip in clips if not clip.holdout]
    return (np.concatenate([p[0] for p in pieces]) if pieces else np.array([]),
            np.concatenate([p[1] for p in pieces]) if pieces else np.array([]))


def digest(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clip', nargs=2, action='append', required=True, metavar=('VIDEO', 'ANNOTATIONS'))
    parser.add_argument('--holdout', action='append', default=[], metavar='VIDEO_FILENAME',
                        help='measure on this recording but never train on it (repeatable)')
    parser.add_argument('--output', default='models/tipnet.onnx')
    parser.add_argument('--iterations', type=int, default=6000)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--initial-checkpoint', help='TipNet checkpoint to fine-tune from')
    parser.add_argument('--allow-unknown-provenance', action='store_true',
                        help='explicitly allow loading a legacy checkpoint without provenance metadata')
    parser.add_argument('--min-score', type=float, default=DETECTION_SCORE,
                        help='runtime detection score threshold used for selection and reporting')
    parser.add_argument('--arch', choices=('heatmap', 'roi', 'roi2f'), default='heatmap',
                        help='heatmap (full-frame 1/2-res TipNet) roi (native 1:1 128x128 RoiTipNet) or roi2f (same, 6-channel [t-1, t] input)')
    parser.add_argument('--learning-rate', type=float, default=3e-3)
    args = parser.parse_args()
    validate_min_score(args.min_score)
    is_roi = args.arch in ('roi', 'roi2f')
    temporal = args.arch == 'roi2f'
    if is_roi:
        data.SCALE = 1.0
        data.CROP = 128
    data.TEMPORAL = temporal

    basenames = [os.path.basename(video) for video, _ in args.clip]
    duplicated = sorted({name for name in basenames if basenames.count(name) > 1})
    if duplicated:
        raise ValueError(f'clips com basename duplicado {duplicated}: identidade de clip ambígua; '
                         'renomeie os arquivos para que holdout e proveniência sejam corretos')
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    clips = [data.Clip(video, annotations, holdout=os.path.basename(video) in args.holdout)
             for video, annotations in args.clip]
    unknown = set(args.holdout) - {c.name for c in clips}
    if unknown:
        raise ValueError(f'--holdout sem clip correspondente: {sorted(unknown)}')
    sampler = data.TemporalSampler(clips) if temporal else data.Sampler(clips)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    num_workers = min(4, os.cpu_count() or 2)
    stream_cls = RoiStream if is_roi else Stream
    loader = torch.utils.data.DataLoader(stream_cls(sampler, args.seed), batch_size=48, num_workers=num_workers,
                                         pin_memory=(device.type == 'cuda'), persistent_workers=(num_workers > 0))
    model = RoiTipNet(in_channels=6 if temporal else 3) if is_roi else TipNet()
    initial_checkpoint_sha256 = None
    initial_provenance_status = 'none'
    parent_provenance = None
    video_sha256_by_clip = {c.name: digest(v) for c, (v, _) in zip(clips, args.clip)}
    annotations_sha256_by_clip = {c.name: digest(a) for c, (_, a) in zip(clips, args.clip)}
    if args.initial_checkpoint:
        holdout_vids = [video_sha256_by_clip[c.name] for c in clips if c.holdout]
        holdout_anns = [annotations_sha256_by_clip[c.name] for c in clips if c.holdout]
        state, initial_provenance_status, parent_provenance = load_initial_checkpoint(
            args.initial_checkpoint, args.holdout, allow_unknown_provenance=args.allow_unknown_provenance,
            holdout_video_sha256=holdout_vids, holdout_annotations_sha256=holdout_anns)
        model.load_state_dict(state)
        initial_checkpoint_sha256 = digest(args.initial_checkpoint)
        print(f'initialized from checkpoint sha256={initial_checkpoint_sha256} '
              f'provenance={initial_provenance_status}', flush=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.learning_rate, total_steps=args.iterations)
    best, best_state, step, iterator = None, None, 0, iter(loader)
    while step < args.iterations:
        if args.arch == 'heatmap' and step == args.iterations // 2:  # second half: also train on the model's own false peaks
            model.eval()
            sampler.hard = mine(model, sampler)
            print(f'mined {len(sampler.hard)} hard negatives', flush=True)
            del iterator, loader
            loader = torch.utils.data.DataLoader(Stream(sampler, args.seed + 1), batch_size=48, num_workers=num_workers,
                                                 pin_memory=(device.type == 'cuda'),
                                                 persistent_workers=(num_workers > 0))
            iterator = iter(loader)
        step += 1
        model.train()
        if is_roi:
            images, tx, ty, present, c_val, c_mask = next(iterator)
            images = images.to(device).float() / 255
            loss = roi_loss_function(*model(images), tx.to(device), ty.to(device),
                                     present.to(device), c_val.to(device), c_mask.to(device))
        else:
            images, heat, offset, mask, truth_contact, contact_mask = next(iterator)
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
            if is_roi:
                pieces = [score_roi(model, clip, 'val', temporal=temporal) for clip in clips if not clip.holdout]
                errors = np.concatenate([p[0] for p in pieces]) if pieces else np.array([])
                val_scores = np.concatenate([p[1] for p in pieces]) if pieces else np.array([])
            else:
                errors, val_scores = pooled_validation(model, clips)
            key = selection_key(errors, val_scores, step, min_score=args.min_score)
            print(f'step {step} loss {loss.item():.3f} val usable15={key[0]}/{len(errors)} '
                  f'found={key[1]}/{len(errors)} median={np.median(errors) if len(errors) else float("nan"):.1f}px',
                  flush=True)
            if best is None or key > best:
                best, best_state = key, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    report = {}
    metrics = {}
    for clip in clips:
        entry = {}
        for split in ('train', 'val', 'test'):
            errors, scores, hidden, frames = score_roi(model, clip, split, temporal=temporal) if is_roi else score(model, clip, split)
            if len(errors) or len(hidden):
                entry[split] = summarize(errors, scores, hidden, frames, min_score=args.min_score)
                metrics[f'{clip.name}:{split}'] = {k: v for k, v in entry[split].items() if k != 'frames'}
        if is_roi:
            vals = []
            for seq in clip.negative_eval_sequences:
                img = clip.frames[seq]
                x0 = max(0, img.shape[1] // 2 - data.CROP // 2)
                y0 = max(0, img.shape[0] // 2 - data.CROP // 2)
                crop = (slice(y0, y0 + data.CROP), slice(x0, x0 + data.CROP))
                vals.append(detect_roi(model, img[crop], img[crop] if temporal else None)[0])
            entry['false_alarms'] = (
                {'frames': len(vals), 'max_score': round(max(vals), 3),
                 'above_threshold': int(sum(v >= args.min_score for v in vals))} if vals else None
            )
            entry['exposure_probe'] = None
            entry['synthetic_probe'] = None
        else:
            entry['false_alarms'] = false_alarms(model, clip, min_score=args.min_score)
            entry['exposure_probe'] = exposure_probe(model, clip, min_score=args.min_score)
            entry['synthetic_probe'] = synthetic_probe(model, clip, min_score=args.min_score)
        report[clip.name] = {'holdout': clip.holdout,
                             'negative_frames': {'train': len(clip.negative_train_sequences),
                                                 'eval': len(clip.negative_eval_sequences)}, **entry}

    parent_trained = set((parent_provenance or {}).get('trained_clips', []))
    parent_vid = set((parent_provenance or {}).get('trained_video_sha256', []))
    parent_ann = set((parent_provenance or {}).get('trained_annotations_sha256', []))
    trained_clips = sorted(parent_trained | {c.name for c in clips if not c.holdout})
    trained_video_sha256 = sorted(parent_vid | {video_sha256_by_clip[c.name] for c in clips if not c.holdout})
    trained_annotations_sha256 = sorted(parent_ann | {annotations_sha256_by_clip[c.name] for c in clips if not c.holdout})
    holdout_clips = sorted(c.name for c in clips if c.holdout)
    annotations_sha256 = annotations_sha256_by_clip
    torch.save({
        'state_dict': model.state_dict(),
        'provenance': {
            'trained_clips': trained_clips,
            'trained_video_sha256': trained_video_sha256,
            'trained_annotations_sha256': trained_annotations_sha256,
            'holdout_clips': holdout_clips,
            'annotations_sha256': annotations_sha256,
            'parent_checkpoint_sha256': initial_checkpoint_sha256,
            'parent_provenance_status': initial_provenance_status,
        },
    }, os.path.splitext(args.output)[0] + '.pt')
    model_cpu = model.to('cpu').eval()
    channels = 6 if temporal else 3
    if is_roi:
        torch.onnx.export(model_cpu, (torch.zeros(1, channels, 128, 128),), args.output, input_names=['image'],
                          output_names=['xy', 'presence', 'contact'], opset_version=18, dynamo=False)
    else:
        torch.onnx.export(model_cpu, (torch.zeros(1, 3, 128, 128),), args.output, input_names=['image'],
                          output_names=['heat', 'offset', 'contact'], opset_version=18, dynamo=False,
                          dynamic_axes={'image': {2: 'h', 3: 'w'},
                                        'heat': {2: 'out_h', 3: 'out_w'},
                                        'offset': {2: 'out_h', 3: 'out_w'},
                                        'contact': {2: 'out_h', 3: 'out_w'}})
    manifest = {'model_sha256': digest(args.output), 'arch': args.arch,
                'initial_checkpoint_sha256': initial_checkpoint_sha256,
                'initial_checkpoint_provenance_status': initial_provenance_status,
                'trained_clips': trained_clips, 'holdout_clips': holdout_clips,
                'trained_video_sha256': trained_video_sha256,
                'trained_annotations_sha256': trained_annotations_sha256,
                'learning_rate': args.learning_rate, 'seed': args.seed, 'iterations': args.iterations,
                'selected_step': best[3], 'detection_score': args.min_score,
                'annotations_sha256': annotations_sha256,
                'parameters': sum(p.numel() for p in model.parameters()), 'metrics': metrics,
                'smoke_input_shapes': {'image': [1, channels if is_roi else 3, 128, 128]}, 'clips': report}
    with open(os.path.splitext(args.output)[0] + '.json', 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=1)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
