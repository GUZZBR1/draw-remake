"""Validation and release identity for small ONNX model artifacts."""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

MAX_MODEL_BYTES = 400 * 1024
MAX_PARAMETERS = 100_000


class ModelArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class ModelArtifact:
    root: Path
    onnx_path: Path
    manifest_path: Path
    sha256: str
    manifest_sha256: str
    size_bytes: int
    manifest: dict

    @property
    def relative_onnx(self):
        return self.onnx_path.relative_to(self.root).as_posix()

    @property
    def model_key(self):
        relative = self.onnx_path.relative_to(self.root).with_suffix('').as_posix()
        return slugify(relative.replace('/', '-'))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def slugify(value):
    slug = re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')
    slug = re.sub(r'-+', '-', slug)
    return slug or 'model'


def release_fingerprint(artifact):
    identity = (artifact.sha256 + artifact.manifest_sha256).encode('ascii')
    return hashlib.sha256(identity).hexdigest()


def release_tag(artifact):
    return f'model-{artifact.model_key}-{release_fingerprint(artifact)[:16]}'


def release_title(artifact):
    return f'{artifact.model_key} {artifact.sha256[:12]}'


def checksums_text(artifact):
    return (f'{artifact.sha256}  {artifact.onnx_path.name}\n'
            f'{artifact.manifest_sha256}  {artifact.manifest_path.name}\n')


def release_notes(artifact, commit):
    lines = [
        f'## `{artifact.model_key}`',
        '',
        f'- artifact: `{artifact.relative_onnx}`',
        f'- sha256: `{artifact.sha256}`',
        f'- size: {artifact.size_bytes} bytes',
        f'- parameters: {artifact.manifest.get("parameters")}',
        f'- source commit: `{commit}`',
    ]
    for key in ('seed', 'iterations', 'annotations_sha256'):
        if key in artifact.manifest:
            lines.append(f'- {key}: `{artifact.manifest[key]}`')

    metrics = artifact.manifest.get('metrics')
    if isinstance(metrics, dict) and metrics:
        lines.extend(['', '### Metrics'])
        for split in sorted(metrics):
            values = metrics[split]
            if not isinstance(values, dict):
                continue
            parts = []
            for key in ('visible', 'median_px', 'p90_px', 'within_15px'):
                if key in values:
                    parts.append(f'{key}={values[key]}')
            if not parts:
                for key, value in list(values.items())[:4]:
                    if isinstance(value, (int, float, str, bool)):
                        parts.append(f'{key}={value}')
            if parts:
                lines.append(f'- `{split}`: ' + ', '.join(parts))
    lines.extend(['', 'Published automatically after the main-branch test suite passes.'])
    return '\n'.join(lines) + '\n'


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_artifact(root, onnx_path):
    errors = []
    manifest = {}
    manifest_path = onnx_path.with_suffix('.json')
    if onnx_path.is_symlink():
        raise ModelArtifactError(f'{onnx_path}: symlinks are not publishable model artifacts')
    sha256 = sha256_file(onnx_path)
    size_bytes = onnx_path.stat().st_size

    if size_bytes == 0:
        errors.append(f'{onnx_path}: empty ONNX artifact')
    if size_bytes > MAX_MODEL_BYTES:
        errors.append(f'{onnx_path}: {size_bytes} bytes exceeds the {MAX_MODEL_BYTES}-byte model budget')
    if not manifest_path.is_file():
        errors.append(f'{manifest_path}: missing manifest for {onnx_path.name}')
    else:
        try:
            with open(manifest_path, encoding='utf-8') as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f'{manifest_path}: invalid JSON manifest: {exc}')
            manifest = {}
        if not isinstance(manifest, dict):
            errors.append(f'{manifest_path}: manifest must be a JSON object')
            manifest = {}

    if isinstance(manifest, dict):
        if manifest.get('model_sha256') != sha256:
            errors.append(f'{manifest_path}: model_sha256 does not match {onnx_path.name}')
        parameters = manifest.get('parameters')
        if not _positive_int(parameters):
            errors.append(f'{manifest_path}: parameters must be a positive integer')
        elif parameters > MAX_PARAMETERS:
            errors.append(f'{manifest_path}: {parameters} parameters exceeds the {MAX_PARAMETERS}-parameter budget')
        metrics = manifest.get('metrics')
        if not isinstance(metrics, dict) or not metrics:
            errors.append(f'{manifest_path}: metrics must be a non-empty object')
        smoke_shapes = manifest.get('smoke_input_shapes')
        if smoke_shapes is not None:
            valid = isinstance(smoke_shapes, dict) and all(
                isinstance(name, str) and name and isinstance(shape, list) and shape
                and all(_positive_int(dimension) for dimension in shape)
                for name, shape in smoke_shapes.items())
            if not valid:
                errors.append(f'{manifest_path}: smoke_input_shapes must map input names to positive integer shapes')

    if errors:
        raise ModelArtifactError('\n'.join(errors))
    return ModelArtifact(root=root, onnx_path=onnx_path, manifest_path=manifest_path,
                         sha256=sha256, manifest_sha256=sha256_file(manifest_path),
                         size_bytes=size_bytes, manifest=manifest)


def validate_models(root):
    root = Path(root).resolve()
    errors = []
    if not root.is_dir():
        raise ModelArtifactError(f'{root}: model directory does not exist')
    onnx_paths = sorted(path for path in root.rglob('*.onnx') if path.is_file())
    if not onnx_paths:
        raise ModelArtifactError(f'{root}: no .onnx model artifacts found')

    artifacts = []
    for onnx_path in onnx_paths:
        try:
            artifacts.append(load_artifact(root, onnx_path))
        except ModelArtifactError as exc:
            errors.extend(str(exc).splitlines())
    if errors:
        raise ModelArtifactError('model artifact validation failed:\n' + '\n'.join(errors))
    return artifacts
