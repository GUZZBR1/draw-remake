#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path


def load_dataset_module(path):
    sys.modules.setdefault('cv2', types.ModuleType('cv2'))
    sys.modules.setdefault('numpy', types.ModuleType('numpy'))
    spec = importlib.util.spec_from_file_location('train_dataset', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_annotations(path, video_hash, sequences=(3, 7)):
    meta = {'type': 'meta'}
    if video_hash is not None:
        meta['video_sha256'] = video_hash
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(meta) + '\n')
        for sequence in sequences:
            handle.write(json.dumps({'type': 'frame', 'sequence': sequence, 'visibility': 'visible',
                                     'tip_image': [10.0, 20.0]}) + '\n')


def expect_value_error(fn, needle):
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), str(exc)
        return
    raise AssertionError(f'esperava ValueError contendo {needle!r}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    args = parser.parse_args()
    dataset = load_dataset_module(args.dataset)

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        video_a = root / 'a.mp4'
        video_b = root / 'b.mp4'
        annotations = root / 'annotations.jsonl'
        video_a.write_bytes(b'video-a')
        video_b.write_bytes(b'video-b')

        write_annotations(annotations, sha256(b'video-a'))
        records = dataset.load_annotations(annotations, video_path=video_a)
        assert [record['sequence'] for record in records] == [3, 7]
        assert all(record['type'] == 'frame' for record in records)

        try:
            dataset.load_annotations(annotations)
        except TypeError:
            pass
        else:
            raise AssertionError('load_annotations não pode aceitar treino sem video_path')

        expect_value_error(lambda: dataset.load_annotations(annotations, video_path=video_b),
                           'video_sha256 mismatch')

        write_annotations(annotations, None)
        expect_value_error(lambda: dataset.load_annotations(annotations, video_path=video_a),
                           'video_sha256')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
