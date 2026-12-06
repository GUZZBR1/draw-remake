#!/usr/bin/env python3
"""Run a real ONNX Runtime inference smoke test for every validated model artifact."""
import argparse
import subprocess

from model_artifacts import ModelArtifactError, validate_models


def smoke_command(executable, artifact):
    command = [str(executable), str(artifact.onnx_path)]
    shapes = artifact.manifest.get('smoke_input_shapes', {})
    for name in sorted(shapes):
        dimensions = ','.join(str(value) for value in shapes[name])
        command.extend(['--input', f'{name}={dimensions}'])
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='models')
    parser.add_argument('--exe', default='build/src/drawremake_onnx_smoke')
    args = parser.parse_args()
    try:
        artifacts = validate_models(args.root)
    except ModelArtifactError as exc:
        print(str(exc))
        return 1

    failures = 0
    for artifact in artifacts:
        command = smoke_command(args.exe, artifact)
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=False)
        output = (result.stdout + result.stderr).strip()
        if result.returncode == 0:
            print(f'{artifact.relative_onnx}: {output}')
        else:
            failures += 1
            print(f'{artifact.relative_onnx}: smoke failed\n{output}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
