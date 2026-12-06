#!/usr/bin/env python3
"""Install the pinned Linux x64 ONNX Runtime redistribution used by native CI builds."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

VERSION = '1.32.0'
URL = ('https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/'
       f'{VERSION}/microsoft.ml.onnxruntime.{VERSION}.nupkg')
ARCHIVE_SHA256 = 'a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db'
LIB_SHA256 = '4213d6d8c42ac4754865849cb139d31fc39127db6a326babf90bbc81a6eb52fc'
PROVIDERS_SHA256 = '8ef51f6bf2c621fc129f625b22241fa6f9a5870bc08eaf2fdd279169ec40d09a'
LINUX_LIBS = {
    'runtimes/linux-x64/native/libonnxruntime.so': 'libonnxruntime.so',
    'runtimes/linux-x64/native/libonnxruntime_providers_shared.so': 'libonnxruntime_providers_shared.so',
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def payload_valid(dest):
    lib = dest / 'lib' / 'libonnxruntime.so'
    providers = dest / 'lib' / 'libonnxruntime_providers_shared.so'
    header = dest / 'include' / 'onnxruntime_cxx_api.h'
    return (header.is_file() and lib.is_file() and providers.is_file()
            and sha256_file(lib) == LIB_SHA256 and sha256_file(providers) == PROVIDERS_SHA256)


def cache_valid(dest):
    soname = dest / 'lib' / 'libonnxruntime.so.1'
    return (payload_valid(dest) and soname.is_symlink()
            and os.readlink(soname) == 'libonnxruntime.so')


def ensure_soname(lib_dir):
    soname = lib_dir / 'libonnxruntime.so.1'
    if soname.exists() or soname.is_symlink():
        soname.unlink()
    soname.symlink_to('libonnxruntime.so')


def download_archive(path):
    request = urllib.request.Request(URL, headers={'User-Agent': 'drawremake-ci'})
    with urllib.request.urlopen(request, timeout=120) as response, open(path, 'wb') as output:
        shutil.copyfileobj(response, output, 1 << 20)
    actual = sha256_file(path)
    if actual != ARCHIVE_SHA256:
        raise RuntimeError(f'ONNX Runtime archive sha256 mismatch: expected {ARCHIVE_SHA256}, got {actual}')


def extract_archive(archive, dest):
    include = dest / 'include'
    lib = dest / 'lib'
    include.mkdir(parents=True, exist_ok=True)
    lib.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(archive) as package:
        names = set(package.namelist())
        missing = [name for name in LINUX_LIBS if name not in names]
        if missing:
            raise RuntimeError(f'ONNX Runtime package is missing Linux libraries: {missing}')
        for name in names:
            if name.startswith('build/native/include/') and not name.endswith('/'):
                target = include / name.rsplit('/', 1)[-1]
            elif name in LINUX_LIBS:
                target = lib / LINUX_LIBS[name]
            else:
                continue
            with package.open(name) as source, open(target, 'wb') as output:
                shutil.copyfileobj(source, output, 1 << 20)
            if target.suffix == '.so':
                target.chmod(0o755)
            extracted += 1
    ensure_soname(lib)
    if extracted < 2:
        raise RuntimeError('ONNX Runtime extraction produced too few files')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dest', required=True)
    args = parser.parse_args()
    dest = Path(args.dest).resolve()
    if payload_valid(dest):
        ensure_soname(dest / 'lib')
    if cache_valid(dest):
        print(f'ONNX Runtime {VERSION} already valid at {dest}')
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='onnxruntime-download-') as temporary:
        archive = Path(temporary) / 'onnxruntime.nupkg'
        download_archive(archive)
        extract_archive(archive, dest)
    if not cache_valid(dest):
        raise RuntimeError(f'ONNX Runtime installation at {dest} did not verify')
    print(f'installed ONNX Runtime {VERSION} at {dest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
