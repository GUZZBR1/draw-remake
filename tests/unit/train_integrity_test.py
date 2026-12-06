#!/usr/bin/env python3
"""Unit tests for checkpoint provenance (Issue #5) and runtime-aligned recall/selection (Issue #7)."""
import argparse
import importlib.util
import json
import statistics
import sys
import tempfile
import types
from pathlib import Path


def install_stubs_if_missing():
    """Allow testing pure provenance/selection/summarize logic even when torch/numpy/cv2 are absent."""
    if 'numpy' not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            np_mod = types.ModuleType('numpy')

            class FakeArray(list):
                def __le__(self, other):
                    return FakeArray([x <= other for x in self])

                def __ge__(self, other):
                    return FakeArray([x >= other for x in self])

                def __and__(self, other):
                    return FakeArray([a and b for a, b in zip(self, other)])

                def sum(self):
                    return sum(int(bool(x)) for x in self)

            np_mod.array = lambda xs: FakeArray(xs)
            np_mod.median = lambda xs: float(statistics.median(xs))
            np_mod.percentile = lambda xs, q: float(sorted(xs)[min(len(xs) - 1, int(round((q / 100.0) * (len(xs) - 1))))])
            sys.modules['numpy'] = np_mod

    if 'cv2' not in sys.modules:
        try:
            import cv2  # noqa: F401
        except ImportError:
            sys.modules['cv2'] = types.ModuleType('cv2')

    if 'torch' not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            torch_mod = types.ModuleType('torch')
            torch_mod.utils = types.SimpleNamespace(data=types.SimpleNamespace(IterableDataset=object))
            torch_mod.no_grad = lambda: (lambda fn: fn)
            torch_mod.load = lambda path, **kwargs: json.loads(Path(path).read_text(encoding='utf-8'))
            torch_mod.save = lambda obj, path: Path(path).write_text(json.dumps(obj), encoding='utf-8')
            nn_mod = types.ModuleType('torch.nn')
            nn_mod.Module = object
            torch_mod.nn = nn_mod
            sys.modules['torch'] = torch_mod
            sys.modules['torch.nn'] = nn_mod


def load_module(path):
    install_stubs_if_missing()
    spec = importlib.util.spec_from_file_location('train_mod', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_provenance_guard(train):
    import numpy as np  # noqa: F401
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        clean_pt = Path(tmp) / 'clean.pt'
        legacy_pt = Path(tmp) / 'legacy.pt'
        state = {'w': [0.0]}
        torch.save({
            'state_dict': state,
            'provenance': {
                'trained_clips': ['clip_a.mp4'],
                'trained_video_sha256': ['vid_a'],
                'trained_annotations_sha256': ['ann_a'],
                'holdout_clips': ['clip_b.mp4'],
            },
        }, clean_pt)
        torch.save(state, legacy_pt)

        loaded, status, prov = train.load_initial_checkpoint(str(clean_pt), ['clip_b.mp4'])
        assert status == 'verified' and 'w' in loaded and prov['trained_clips'] == ['clip_a.mp4']

        # Incomplete lineage (missing cumulative hashes) must be treated as unknown
        incomplete_pt = Path(tmp) / 'incomplete.pt'
        torch.save({'state_dict': state, 'provenance': {'trained_clips': ['clip_a.mp4'], 'parent_provenance_status': 'verified'}},
                   incomplete_pt)
        try:
            train.load_initial_checkpoint(str(incomplete_pt), ['clip_b.mp4'], allow_unknown_provenance=False)
            raise AssertionError('expected ValueError for incomplete lineage')
        except ValueError as exc:
            assert 'incompleta' in str(exc)
        _, status, _ = train.load_initial_checkpoint(str(incomplete_pt), ['clip_b.mp4'], allow_unknown_provenance=True)
        assert status == 'unknown'

        # Issue #16: empty hash lists when trained_clips is non-empty must be treated as unknown
        empty_hash_pt = Path(tmp) / 'empty_hash.pt'
        torch.save({
            'state_dict': state,
            'provenance': {
                'trained_clips': ['clip_a.mp4'],
                'trained_video_sha256': [],
                'trained_annotations_sha256': [],
                'parent_provenance_status': 'verified',
            },
        }, empty_hash_pt)
        try:
            train.load_initial_checkpoint(str(empty_hash_pt), ['clip_b.mp4'], allow_unknown_provenance=False)
            raise AssertionError('expected ValueError for empty hash lists')
        except ValueError as exc:
            assert 'incompleta' in str(exc)
        _, status, _ = train.load_initial_checkpoint(str(empty_hash_pt), ['clip_b.mp4'], allow_unknown_provenance=True)
        assert status == 'unknown'

        try:
            train.load_initial_checkpoint(str(clean_pt), ['clip_a.mp4'])
            raise AssertionError('expected ValueError on holdout contamination')
        except ValueError as exc:
            assert 'clip_a.mp4' in str(exc)

        try:
            train.load_initial_checkpoint(str(legacy_pt), ['clip_b.mp4'], allow_unknown_provenance=False)
            raise AssertionError('expected ValueError on unknown provenance')
        except ValueError as exc:
            assert 'proveniência' in str(exc)

        loaded, status, prov = train.load_initial_checkpoint(str(legacy_pt), ['clip_b.mp4'],
                                                             allow_unknown_provenance=True)
        assert status == 'unknown' and prov is None and 'w' in loaded

        # Issue #12: child of unknown-provenance parent must remain unknown, never verified
        child_unknown_pt = Path(tmp) / 'child_unknown.pt'
        torch.save({
            'state_dict': state,
            'provenance': {
                'trained_clips': ['clip_a.mp4'],
                'trained_video_sha256': ['vid_a'],
                'trained_annotations_sha256': ['ann_a'],
                'parent_provenance_status': 'unknown',
            },
        }, child_unknown_pt)
        try:
            train.load_initial_checkpoint(str(child_unknown_pt), ['clip_b.mp4'], allow_unknown_provenance=False)
            raise AssertionError('expected ValueError for child inheriting unknown provenance')
        except ValueError as exc:
            assert 'desconhecida' in str(exc)
        _, status, _ = train.load_initial_checkpoint(str(child_unknown_pt), ['clip_b.mp4'],
                                                     allow_unknown_provenance=True)
        assert status == 'unknown'

        # Issue #13: renamed holdout clip with same video_sha256 or annotations_sha256 must be rejected
        hash_pt = Path(tmp) / 'hash.pt'
        torch.save({
            'state_dict': state,
            'provenance': {
                'trained_clips': ['orig.mp4'],
                'trained_video_sha256': ['sha_vid_1'],
                'trained_annotations_sha256': ['sha_ann_1'],
                'parent_provenance_status': 'none',
            },
        }, hash_pt)
        try:
            train.load_initial_checkpoint(str(hash_pt), ['renamed.mp4'], holdout_video_sha256=['sha_vid_1'])
            raise AssertionError('expected ValueError on video_sha256 overlap')
        except ValueError as exc:
            assert 'sha_vid_1' in str(exc)
        try:
            train.load_initial_checkpoint(str(hash_pt), ['renamed.mp4'], holdout_annotations_sha256=['sha_ann_1'])
            raise AssertionError('expected ValueError on annotations_sha256 overlap')
        except ValueError as exc:
            assert 'sha_ann_1' in str(exc)


def test_runtime_aligned_eval_and_selection(train):
    import numpy as np

    assert train.DETECTION_SCORE == 0.50

    errors = np.array([2.0, 3.0, 4.0, 40.0])
    scores = np.array([0.65, 0.45, 0.30, 0.55])
    hidden = np.array([0.10])
    summary = train.summarize(errors, scores, hidden, min_score=0.50)
    assert summary['usable_within_15px'] == 1
    assert summary['usable_recall'] == 0.25
    assert summary['found'] == 2
    assert summary['loss_rate'] == 0.5
    assert summary['diagnostic_argmax_within_15px'] == 3

    high_raw_low_conf = train.selection_key(np.array([2.0, 2.0, 2.0]), np.array([0.40, 0.40, 0.40]), step=1000)
    high_usable = train.selection_key(np.array([4.0, 4.0, 30.0]), np.array([0.60, 0.60, 0.20]), step=500)
    assert high_usable > high_raw_low_conf

    # Issue #14: summarize_probe respects custom min_score
    probe = train.summarize_probe([2.0, 3.0], [0.45, 0.70], min_score=0.40)
    assert probe['found'] == 2
    probe_strict = train.summarize_probe([2.0, 3.0], [0.45, 0.70], min_score=0.60)
    assert probe_strict['found'] == 1

    # Issue #15: validate_min_score rejects out-of-range and NaN
    assert train.validate_min_score(0.0) == 0.0
    assert train.validate_min_score(1.0) == 1.0
    for bad in (-0.1, 1.5, float('nan'), float('inf')):
        try:
            train.validate_min_score(bad)
            raise AssertionError(f'expected ValueError for min_score={bad}')
        except ValueError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    args = parser.parse_args()
    train = load_module(args.train)
    test_provenance_guard(train)
    test_runtime_aligned_eval_and_selection(train)
    print('train_integrity_test ok')


if __name__ == '__main__':
    main()
