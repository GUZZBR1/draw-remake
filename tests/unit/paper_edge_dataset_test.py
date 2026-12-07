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

    # The candidate is the ink-to-paper transition on a printed rule: ink is on its outside and
    # paper returns farther outside. A physical positive keeps the opposite desk-to-paper profile,
    # including a bright surface beyond a narrow dark gap.
    thick_rule = None
    for seed in range(256):
        candidate = data.sample(seed, 'print_thick_rule')
        boundary = data.CENTER + candidate['offset']
        profile = candidate['image'].astype(np.float32).mean(axis=(0, 2))
        paper_level = float(np.percentile(profile, 80))
        if (candidate['valid'] == 1.0 and boundary >= 8 and boundary + 5 < data.WIDTH and
                profile[boundary + 1:boundary + 5].mean() > paper_level * 0.75 and
                profile[boundary - 4:boundary].mean() < paper_level * 0.70 and
                profile[:boundary - 5].max() > paper_level * 0.75):
            thick_rule = candidate
            break
    assert thick_rule is not None, 'thick print must put ink before the candidate and paper after it'

    bright_positive = data.sample(1234, 'physical_bright_beyond_dark')
    boundary = data.CENTER + bright_positive['offset']
    positive_profile = bright_positive['image'].astype(np.float32).mean(axis=(0, 2))
    assert bright_positive['edge'] == 1.0 and bright_positive['valid'] == 1.0
    assert positive_profile[boundary + 1:boundary + 5].mean() > positive_profile[boundary - 4:boundary].mean()
    assert positive_profile[:boundary - 5].max() > positive_profile[boundary - 4:boundary].mean()

    batch, offset, edge, valid = data.encode_batch([first, ambiguous])
    assert batch.shape == (2, 3, data.HEIGHT, data.WIDTH)
    assert batch.dtype == np.float32
    assert offset.shape == edge.shape == valid.shape == (2,)
    assert 0.0 <= float(batch.min()) and float(batch.max()) <= 1.0

    train_source = open(args.train, encoding='utf-8').read()
    assert "'production_promotion': False" in train_source
    assert "weight=valid" in train_source  # ambiguous strips do not supervise edge truth
    assert "holdout_families" in train_source
    assert "false_accept_rate = metrics['negative_false_accept_rate']" in train_source
    assert "1.0 if false_accept_rate is None else false_accept_rate" in train_source
    lines = [line.strip() for line in train_source.splitlines()]
    evaluation_line = next(i for i, line in enumerate(lines)
                           if 'metrics = evaluate(model, train_families,' in line)
    assert lines[evaluation_line + 1] == 'model.train()'
    selected_line = next(i for i, line in enumerate(lines) if 'model.load_state_dict(best_state)' in line)
    holdout_line = next(i for i, line in enumerate(lines)
                        if 'holdout_metrics = evaluate(model, evaluation_families,' in line)
    assert evaluation_line < selected_line < holdout_line
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
