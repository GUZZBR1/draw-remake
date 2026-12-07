#!/usr/bin/env python3
import argparse
import importlib.util
import sys

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def load_module(path):
    spec = importlib.util.spec_from_file_location('paper_edge_dataset', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--train', required=True)
    args = parser.parse_args()
    if np is None:
        # Training dependencies are optional on machines that only build/run the C++ product.
        # Still fail if the generator file is absent or syntactically invalid.
        source = open(args.dataset, encoding='utf-8').read()
        compile(source, args.dataset, 'exec')
        assert 'FAMILIES' in source and 'ambiguous_thick_print' in source
        train_source = open(args.train, encoding='utf-8').read()
        compile(train_source, args.train, 'exec')
        assert "'production_promotion': False" in train_source
        assert "--holdout-family" in train_source
        print('numpy unavailable: syntax/structure check only')
        return 0
    data = load_module(args.dataset)

    first = data.sample(123, 'physical_bright_beyond_dark')
    second = data.sample(123, 'physical_bright_beyond_dark')
    assert first['image'].tobytes() == second['image'].tobytes()
    assert first['edge'] == second['edge'] == 1.0
    assert first['valid'] == 1.0
    assert first['image'].shape == (data.HEIGHT, data.WIDTH, 3)
    assert first['image'].dtype == np.uint8

    ambiguous = data.sample(124, 'ambiguous_thick_print')
    assert ambiguous['edge'] == 0.0
    assert ambiguous['valid'] == 0.0

    for family in data.FAMILIES:
        record = data.sample(1000 + len(family), family)
        assert record['family'] == family
        assert 0 <= record['offset_index'] < len(data.OFFSETS)
        assert data.OFFSETS[record['offset_index']] == record['offset']
        assert record['valid'] in (0.0, 1.0)
        assert record['edge'] in (0.0, 1.0)

    train, test = data.split_families(['print_thick_rule', 'physical_bright_beyond_dark'])
    assert not set(train) & set(test)
    assert 'print_thin_rule' in train
    assert 'print_thick_rule' in test
    try:
        data.split_families(data.FAMILIES)
    except ValueError as exc:
        assert 'both train and holdout' in str(exc)
    else:
        raise AssertionError('splitting away every family must fail')

    batch, offset, edge, valid = data.encode_batch([first, ambiguous])
    assert batch.shape == (2, 3, data.HEIGHT, data.WIDTH)
    assert batch.dtype == np.float32
    assert offset.shape == edge.shape == valid.shape == (2,)
    assert 0.0 <= float(batch.min()) and float(batch.max()) <= 1.0

    train_source = open(args.train, encoding='utf-8').read()
    assert "'production_promotion': False" in train_source
    assert "weight=valid" in train_source  # ambiguous strips do not supervise edge truth
    assert "holdout_families" in train_source
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
