from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import pytest
import torch

from ml4t.models._internal.torch_runtime import (
    resolve_device,
    resolve_dtype,
    run_lstm,
    seed_torch,
)


@dataclass(frozen=True)
class _FakeDevice:
    type: str


class _FakeCuda:
    def __init__(self, available: bool) -> None:
        self.available = available
        self.seeds: list[int] = []

    def is_available(self) -> bool:
        return self.available

    def manual_seed_all(self, seed: int) -> None:
        self.seeds.append(seed)

    def device_count(self) -> int:
        return 1 if self.available else 0


class _FakeMPSBackend:
    def __init__(self, available: bool) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available


class _FakeMPS:
    def __init__(self) -> None:
        self.seeds: list[int] = []

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)


class _FakeTorch:
    float32 = "fake-float32"
    float64 = "fake-float64"

    def __init__(self, *, cuda_available: bool = False, mps_available: bool = False) -> None:
        self.cuda = _FakeCuda(cuda_available)
        self.backends = type(
            "Backends",
            (),
            {
                "mps": _FakeMPSBackend(mps_available),
                "cudnn": type("Cudnn", (), {"benchmark": True, "deterministic": False})(),
            },
        )()
        self.mps = _FakeMPS()
        self.seeds: list[int] = []
        self.deterministic_calls: list[bool] = []

    def device(self, requested: str) -> _FakeDevice:
        if requested != requested.strip().lower():
            raise ValueError("fake torch expects normalized device strings")
        return _FakeDevice(requested.split(":", maxsplit=1)[0])

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)

    def use_deterministic_algorithms(self, enabled: bool) -> None:
        self.deterministic_calls.append(enabled)


def test_resolve_device_cpu() -> None:
    torch = _FakeTorch()

    assert resolve_device(torch, "cpu").type == "cpu"


def test_resolve_device_cuda_when_available() -> None:
    torch = _FakeTorch(cuda_available=True)

    assert resolve_device(torch, "cuda:0").type == "cuda"
    assert resolve_device(torch, "cuda").type == "cuda"


def test_resolve_device_normalizes_cuda_request() -> None:
    torch = _FakeTorch(cuda_available=True)

    assert resolve_device(torch, " CUDA:0 ").type == "cuda"


def test_resolve_device_rejects_unavailable_cuda() -> None:
    torch = _FakeTorch(cuda_available=False)

    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device(torch, "cuda:0")


def test_resolve_device_rejects_out_of_range_cuda_index() -> None:
    torch = _FakeTorch(cuda_available=True)

    with pytest.raises(RuntimeError, match="CUDA index 1"):
        resolve_device(torch, "cuda:1")


def test_resolve_device_mps_when_available() -> None:
    torch = _FakeTorch(mps_available=True)

    assert resolve_device(torch, "mps").type == "mps"


def test_resolve_device_rejects_unavailable_mps() -> None:
    torch = _FakeTorch(mps_available=False)

    with pytest.raises(RuntimeError, match="MPS"):
        resolve_device(torch, "mps")


def test_resolve_device_rejects_unknown_device() -> None:
    with pytest.raises(ValueError, match="requested device"):
        resolve_device(_FakeTorch(), "tpu")


def test_resolve_dtype_maps_supported_precision() -> None:
    torch = _FakeTorch()

    assert resolve_dtype(torch, "float32") == "fake-float32"
    assert resolve_dtype(torch, "float64") == "fake-float64"


def test_resolve_dtype_rejects_unknown_precision() -> None:
    with pytest.raises(ValueError, match="requested dtype"):
        resolve_dtype(_FakeTorch(), "float16")


def test_seed_torch_dispatches_by_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch = _FakeTorch(cuda_available=True, mps_available=True)

    seed_torch(torch, 11, _FakeDevice("cpu"))
    seed_torch(torch, 13, _FakeDevice("cuda"))
    seed_torch(torch, 17, _FakeDevice("mps"))

    assert torch.seeds == [11, 13, 17]
    assert torch.cuda.seeds == [13]
    assert torch.mps.seeds == [17]
    assert torch.deterministic_calls == [True]
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.deterministic is True
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_seed_torch_allows_mps_without_manual_seed() -> None:
    torch = _FakeTorch(mps_available=True)
    torch.mps = object()

    seed_torch(torch, 19, _FakeDevice("mps"))

    assert torch.seeds == [19]


@pytest.mark.parametrize("disabled_mode", [torch.no_grad, torch.inference_mode])
def test_single_sequence_float32_lstm_on_macos_runs_as_a_batch_of_two(
    monkeypatch, disabled_mode
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(torch.backends.mkldnn, "is_available", lambda: True)
    torch.manual_seed(0)

    with disabled_mode():
        # Built inside the mode, as the models build their networks during predict().
        lstm = torch.nn.LSTM(3, 4, num_layers=2, batch_first=True).eval()
        inputs = torch.randn(1, 5, 3)
        state = (torch.randn(2, 1, 4), torch.randn(2, 1, 4))
        batch_sizes: list[int] = []
        hook = lstm.register_forward_pre_hook(lambda _, args: batch_sizes.append(len(args[0])))
        outputs, (h_n, c_n) = run_lstm(torch, lstm, inputs, state)
        hook.remove()
        # A batch of two works on an affected Mac, so it serves as the reference.
        expected, (h_ref, c_ref) = lstm(
            inputs.repeat(2, 1, 1), tuple(value.repeat(1, 2, 1) for value in state)
        )

    assert batch_sizes == [2]
    torch.testing.assert_close(outputs, expected[:1])
    torch.testing.assert_close(h_n, h_ref[:, :1])
    torch.testing.assert_close(c_n, c_ref[:, :1])
