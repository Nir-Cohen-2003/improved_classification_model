"""Trusted-local, immutable training-only TabPFN fitted-state cache.

Archives contain training-derived state and use joblib: never load untrusted files.
Foundation weights are not embedded in the fitted archive.
"""
from __future__ import annotations

import errno
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def array_identity(value: np.ndarray) -> dict:
    value = np.asarray(value)
    if value.dtype.hasobject:
        raise ValueError(f'Cannot identify object array: dtype={value.dtype}, shape={value.shape}.')
    digest = hashlib.sha256()
    # nditer avoids materializing another full-sized contiguous array.
    iterator = np.nditer(value, flags=['external_loop', 'buffered', 'zerosize_ok'],
                         op_flags=['readonly'], order='C', buffersize=131072)
    for chunk in iterator:
        digest.update(chunk.tobytes())
    return {'dtype': value.dtype.str, 'shape': list(value.shape), 'sha256': digest.hexdigest()}


def class_key(name: str) -> str:
    return re.sub(r'[^\w-]', '_', name) + '-' + hashlib.sha256(name.encode()).hexdigest()[:12]


def runtime_identity() -> dict:
    import torch
    return {'python': platform.python_version(), 'tabpfn': importlib.metadata.version('tabpfn'),
            'torch': torch.__version__, 'numpy': np.__version__,
            'scikit-learn': importlib.metadata.version('scikit-learn'),
            'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


def checkpoint_identity(model, kwargs: dict) -> list[dict]:
    from tabpfn.model_loading import resolve_model_path, resolve_model_version
    path = kwargs.get('model_path')
    if path == 'auto':
        path = None
    version = resolve_model_version(path)
    paths, _, _, _ = resolve_model_path(path, 'classifier', version=version.value)
    if not all(p.is_file() for p in paths):
        # Native initialization resolves/downloads automatic models, without fitting.
        model._initialize_model_variables()
    return [{'path': str(p.resolve()), 'sha256': file_digest(p)} for p in paths]


def identity(payload: dict) -> tuple[str, dict]:
    # JSON canonicalization also converts constructor objects to their explicit representation.
    normalized = json.loads(json.dumps(payload, sort_keys=True, default=str))
    data = json.dumps(normalized, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest(), normalized


def _assert_kv(model, *, class_name: str, member: int) -> None:
    import torch
    from tabpfn.inference import InferenceEngineExplicitKVCache
    executor = getattr(model, 'executor_', None)
    caches = getattr(executor, 'kv_caches', None)
    seen: set[int] = set()
    def has_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.numel() > 0
        if id(value) in seen:
            return False
        seen.add(id(value))
        if isinstance(value, dict):
            return any(has_tensor(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return any(has_tensor(v) for v in value)
        if hasattr(value, '__dict__'):
            return any(has_tensor(v) for v in vars(value).values())
        return False
    def nonempty_cache(value):
        seen.clear()
        return has_tensor(value)
    if not isinstance(executor, InferenceEngineExplicitKVCache) or not caches or not all(nonempty_cache(c) for c in caches):
        raise ValueError(f'TabPFN fitted state has no nonempty explicit training KV caches: class={class_name!r}, member={member}, fit_mode={getattr(model, "fit_mode", None)!r}, executor={type(executor).__name__}, cache_count={len(caches) if caches is not None else None}.')


def _publish_directory(source: Path, destination: Path) -> None:
    # Linux renameat2 guarantees an existing (even empty) directory is never replaced.
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = libc.renameat2
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def load_or_fit(*, artifact_dir: Path, class_name: str, member: int, payload: dict,
                factory, device, train_features: np.ndarray, train_labels: np.ndarray):
    """Load trusted local state or fit and publish before returning to query code."""
    from tabpfn.model_loading import load_fitted_tabpfn_model, save_fitted_tabpfn_model
    digest, normalized = identity(payload)
    parent = artifact_dir / 'tabpfn_training_cache' / class_key(class_name) / f'member_{member}'
    destination = parent / digest
    def load():
        metadata_path, state = destination / 'metadata.json', destination / 'state.tabpfn_fit'
        if not metadata_path.is_file() or not state.is_file():
            raise ValueError(f'Incomplete TabPFN cache: path={destination}, expected_identity={digest}, metadata_exists={metadata_path.is_file()}, state_exists={state.is_file()}.')
        metadata = json.loads(metadata_path.read_text())
        observed = file_digest(state)
        if metadata.get('identity_sha256') != digest or metadata.get('identity') != normalized or metadata.get('state_sha256') != observed:
            raise ValueError(f'Corrupt TabPFN cache: path={destination}, expected_identity={digest}, observed_identity={metadata.get("identity_sha256")!r}, expected_state={metadata.get("state_sha256")!r}, observed_state={observed}.')
        model = load_fitted_tabpfn_model(state, device=device)
        _assert_kv(model, class_name=class_name, member=member)
        return model
    if destination.exists():
        print(f'[plasma-inference] TabPFN warm cache class={class_name!r} member={member} path={destination}')
        return load()
    model = factory()
    model.fit(train_features, train_labels)
    _assert_kv(model, class_name=class_name, member=member)
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.building-', dir=parent))
    try:
        state = temporary / 'state.tabpfn_fit'
        save_fitted_tabpfn_model(model, state)
        metadata = {'identity_sha256': digest, 'identity': normalized, 'state_sha256': file_digest(state),
                    'description': 'New deterministic reconstruction from saved training evidence; not the historical estimator.'}
        (temporary / 'metadata.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
        try:
            _publish_directory(temporary, destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not destination.is_dir():
                raise
            del model
            return load()
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f'[plasma-inference] TabPFN cold cache class={class_name!r} member={member} path={destination}')
    return model
