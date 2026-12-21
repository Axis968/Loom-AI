from __future__ import annotations

import pytest
import torch

from loom.backends import (
    BackendNotImplemented,
    get_backend,
    list_backends,
    resolve_device,
)


def test_cpu_backend_is_implemented():
    backend = get_backend("cpu")
    assert backend.info.implemented is True
    assert backend.is_available() is True
    assert backend.device() == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")


def test_cuda_backend_matches_torch():
    backend = get_backend("cuda")
    assert backend.info.implemented is True
    assert backend.is_available() is torch.cuda.is_available()
    if torch.cuda.is_available():
        assert backend.device().type == "cuda"
        assert get_backend("auto").info.name == "cuda"
        assert resolve_device("auto").type == "cuda"
    else:
        with pytest.raises(Exception):
            backend.device()
        assert get_backend("auto").info.name == "cpu"
        assert resolve_device("auto").type == "cpu"


def test_planned_backends_are_declared_but_not_implemented():
    infos = list_backends()
    for name in ("vulkan", "metal", "arm64", "webgpu", "wasm"):
        assert name in infos
        assert infos[name].implemented is False
        backend = get_backend(name)
        assert backend.is_available() is False
        with pytest.raises(BackendNotImplemented) as excinfo:
            backend.device()
        assert name in str(excinfo.value)
        with pytest.raises(BackendNotImplemented):
            resolve_device(name)


def test_unknown_backend_raises():
    with pytest.raises(KeyError):
        get_backend("quantum")
    with pytest.raises(KeyError):
        resolve_device("tpu")
