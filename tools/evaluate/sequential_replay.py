#!/usr/bin/env python3
"""Promotion metric: run drawremake_replay (global model + ROI model, sequential tracker) on a clip and score it.

The isolated-ROI numbers in a training manifest do not describe the deployed path; this does.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tip_eval  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--global-model', default='models/tipnet.onnx')
    parser.add_argument('--roi-model', required=True)
    parser.add_argument('--replay', default='build/src/drawremake_replay')
    parser.add_argument('--tolerance-px', type=float, default=15.0)
    args = parser.parse_args()
    annotations = tip_eval.read_jsonl(args.annotations)
    meta = next(r for r in annotations if r.get('type') == 'meta')
    corners = next((r['paper_corners'] for r in annotations if 'paper_corners' in r), None)
    if corners is None:
        raise SystemExit('anotação sem paper_corners')
    flat = [f'{x / meta["width"]:.5f}' if i == 0 else f'{x / meta["height"]:.5f}'
            for point in corners for i, x in enumerate(point)]
    with tempfile.TemporaryDirectory() as directory:
        out = os.path.join(directory, 'replay.jsonl')
        subprocess.run([args.replay, '--input', args.video, '--paper-corners', *flat, '--pen-model',
                        args.global_model, '--pen-roi-model', args.roi_model, '--output', out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        result = tip_eval.evaluate(annotations, tip_eval.read_jsonl(out), args.tolerance_px)
    print(json.dumps({k: result[k] for k in ('tip_visible_frames', 'tip_reported_when_visible', 'tip_within_tolerance',
                                             'tip_hidden_frames', 'false_visible_when_hidden', 'tip_error_px',
                                             'contact')}, sort_keys=True))


if __name__ == '__main__':
    main()
