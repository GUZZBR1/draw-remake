#!/usr/bin/env python3
import argparse
import json
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--exe', required=True)
args = parser.parse_args()

result = subprocess.run(
    [args.exe, '--frames', '30', '--width', '320', '--height', '240'],
    text=True,
    capture_output=True,
    check=False,
)
assert result.returncode == 0, result.stderr
report = json.loads(result.stdout)
assert report['frames_read'] == 30
assert report['frames_valid'] == 30
assert report['stages']['paper']['count'] == 30
assert report['stages']['total']['count'] == 30
assert report['stages']['paper']['p95_ns'] > 0
print('perf_cli_smoke ok')
