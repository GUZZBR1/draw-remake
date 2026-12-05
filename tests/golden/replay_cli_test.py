#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--exe', required=True)
parser.add_argument('--workdir', required=True)
args = parser.parse_args()

workdir = Path(args.workdir)
workdir.mkdir(parents=True, exist_ok=True)
output = workdir / 'replay.jsonl'
if output.exists():
    output.unlink()

result = subprocess.run(
    [args.exe, '--synthetic', '--synthetic-frames', '6', '--output', str(output)],
    text=True,
    capture_output=True,
    check=False,
)
assert result.returncode == 0, result.stderr
lines = output.read_text().splitlines()
assert len(lines) == 6, f'esperava 6 linhas JSONL, obteve {len(lines)}'
records = [json.loads(line) for line in lines]
assert all(record['type'] == 'paper' for record in records)
assert [record['sequence'] for record in records] == list(range(6))
assert records[0]['status'] == 'detecting'
assert records[1]['status'] == 'detecting'
assert all(record['status'] == 'locked' for record in records[2:])
assert all(len(record['corners_image']) == 4 for record in records)
assert all(0.0 <= record['confidence'] <= 1.0 for record in records)
print('replay_cli_golden ok')
