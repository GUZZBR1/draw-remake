#!/usr/bin/env python3
"""Validate all ONNX model artifacts and their manifests."""
import argparse

from model_artifacts import ModelArtifactError, validate_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', nargs='?', default='models')
    args = parser.parse_args()
    try:
        artifacts = validate_models(args.root)
    except ModelArtifactError as exc:
        print(str(exc))
        return 1
    for artifact in artifacts:
        print(f'{artifact.relative_onnx}: sha256={artifact.sha256} bytes={artifact.size_bytes} '
              f'parameters={artifact.manifest["parameters"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
