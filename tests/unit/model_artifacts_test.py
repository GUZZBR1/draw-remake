#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path


def load_module(path):
    spec = importlib.util.spec_from_file_location('model_artifacts', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_model(root, name='tipnet.onnx', payload=b'fake-onnx', manifest_updates=None):
    onnx = root / name
    onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.write_bytes(payload)
    manifest = {
        'model_sha256': hashlib.sha256(payload).hexdigest(),
        'parameters': 1234,
        'seed': 7,
        'iterations': 100,
        'metrics': {'val': {'visible': 3, 'median_px': 2.5, 'p90_px': 4.0, 'within_15px': 3}},
        'smoke_input_shapes': {'image': [1, 3, 64, 64]},
    }
    if manifest_updates:
        manifest.update(manifest_updates)
    manifest_path = onnx.with_suffix('.json')
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    return onnx, manifest_path


def expect_error(module, root, needle):
    try:
        module.validate_models(root)
    except module.ModelArtifactError as exc:
        assert needle in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'esperava ModelArtifactError contendo {needle!r}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--module', required=True)
    args = parser.parse_args()
    module = load_module(args.module)

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        onnx, manifest_path = write_model(root)
        artifacts = module.validate_models(root)
        assert len(artifacts) == 1
        artifact = artifacts[0]
        assert artifact.model_key == 'tipnet'
        assert artifact.sha256 == hashlib.sha256(b'fake-onnx').hexdigest()
        assert module.release_tag(artifact) == 'model-tipnet-' + module.release_fingerprint(artifact)[:16]
        assert len(module.release_tag(artifact).rsplit('-', 1)[-1]) == 16
        assert module.release_title(artifact).startswith('tipnet ')
        assert artifact.sha256 in module.release_notes(artifact, 'abc123')
        assert 'median_px=2.5' in module.release_notes(artifact, 'abc123')
        checksums = module.checksums_text(artifact)
        assert f'{artifact.sha256}  tipnet.onnx' in checksums
        assert f'{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  tipnet.json' in checksums
        old_tag = module.release_tag(artifact)
        manifest_path.write_text(manifest_path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
        assert module.release_tag(module.validate_models(root)[0]) != old_tag

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        write_model(root, name='nested/contact_net.onnx')
        artifact = module.validate_models(root)[0]
        assert artifact.model_key == 'nested-contact-net'
        assert module.release_tag(artifact).startswith('model-nested-contact-net-')

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        write_model(root, manifest_updates={'model_sha256': '0' * 64})
        expect_error(module, root, 'model_sha256 does not match')

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        write_model(root, manifest_updates={'parameters': module.MAX_PARAMETERS + 1})
        expect_error(module, root, 'parameter budget')

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        write_model(root, payload=b'x' * (module.MAX_MODEL_BYTES + 1))
        expect_error(module, root, 'model budget')

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        write_model(root, manifest_updates={'metrics': {}})
        expect_error(module, root, 'metrics must be a non-empty object')

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        write_model(root, manifest_updates={'smoke_input_shapes': {'image': [1, 0, 64]}})
        expect_error(module, root, 'smoke_input_shapes')

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'models'
        root.mkdir()
        onnx, _ = write_model(root)
        onnx.with_suffix('.json').write_text('{}', encoding='utf-8')
        message = expect_error(module, root, 'model_sha256 does not match')
        assert 'parameters must be a positive integer' in message
        assert 'metrics must be a non-empty object' in message

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
