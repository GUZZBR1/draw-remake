#!/usr/bin/env python3
"""Publish immutable, hash-addressed GitHub releases for every validated model artifact."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from model_artifacts import (ModelArtifactError, checksums_text, release_notes, release_tag,
                             release_title, sha256_file, validate_models)


def run_gh(args, check=True):
    result = subprocess.run(['gh', *args], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if check and result.returncode != 0:
        raise RuntimeError('gh ' + ' '.join(args) + ' failed:\n' + result.stdout + result.stderr)
    return result


def release_exists(repo, tag):
    result = run_gh(['api', f'repos/{repo}/releases/tags/{tag}', '--jq', '.id'], check=False)
    if result.returncode == 0:
        return True
    combined = result.stdout + result.stderr
    if '"status":"404"' in combined or 'HTTP 404' in combined:
        return False
    raise RuntimeError(f'could not inspect release {tag}:\n{combined}')


def asset_digests(repo, tag):
    result = run_gh(['api', f'repos/{repo}/releases/tags/{tag}', '--jq',
                     '.assets[] | .name + " " + (.digest // "")'])
    assets = {}
    for line in result.stdout.splitlines():
        name, _, digest = line.partition(' ')
        assets[name] = digest
    return assets


def publish_one(repo, artifact, commit, workdir):
    tag = release_tag(artifact)
    title = release_title(artifact)
    release_dir = Path(workdir) / tag
    release_dir.mkdir()
    notes = release_dir / 'notes.md'
    checksums = release_dir / 'SHA256SUMS.txt'
    notes.write_text(release_notes(artifact, commit), encoding='utf-8')
    checksums.write_text(checksums_text(artifact), encoding='utf-8')

    if not release_exists(repo, tag):
        created = run_gh(['release', 'create', tag, '--repo', repo, '--title', title,
                          '--notes-file', str(notes), '--target', commit], check=False)
        if created.returncode != 0:
            combined = created.stdout + created.stderr
            if 'already exists' not in combined.lower() or not release_exists(repo, tag):
                raise RuntimeError(f'could not create release {tag}:\n{combined}')
        else:
            print(f'created release {tag}')
    else:
        print(f'release {tag} already exists; verifying assets')

    assets = asset_digests(repo, tag)
    for path in (artifact.onnx_path, artifact.manifest_path, checksums):
        expected = 'sha256:' + sha256_file(path)
        if assets.get(path.name) == expected:
            print(f'verified {path.name} in {tag}')
            continue
        run_gh(['release', 'upload', tag, str(path), '--repo', repo, '--clobber'])
        print(f'uploaded {path.name} to {tag}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='models')
    parser.add_argument('--repo', default=os.environ.get('GITHUB_REPOSITORY'))
    parser.add_argument('--commit', default=os.environ.get('GITHUB_SHA', 'unknown'))
    args = parser.parse_args()
    if not args.repo:
        print('--repo or GITHUB_REPOSITORY is required')
        return 2
    if not (os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')):
        print('GH_TOKEN or GITHUB_TOKEN is required')
        return 2
    try:
        artifacts = validate_models(args.root)
    except ModelArtifactError as exc:
        print(str(exc))
        return 1
    with tempfile.TemporaryDirectory(prefix='drawremake-model-release-') as temporary:
        for artifact in artifacts:
            publish_one(args.repo, artifact, args.commit, temporary)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
