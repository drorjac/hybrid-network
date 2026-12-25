import numpy as np
import pytest
import torch

import gatedphys as gp
from gatedphys import device


@pytest.fixture(autouse=True)
def no_override(monkeypatch):
    monkeypatch.delenv(device.ENV, raising=False)


def test_cpu_is_the_default():
    assert gp.TrainConfig().device == "cpu"
    assert device.pick_device().type == "cpu"


def test_auto_needs_a_gpu_that_passes_the_self_test(monkeypatch):
    monkeypatch.setattr(device, "gpu_ok", lambda n: False)
    assert device.pick_device("auto").type == "cpu"
    monkeypatch.setattr(device, "gpu_ok", lambda n: n == "cuda")
    assert device.pick_device("auto").type == "cuda"
    monkeypatch.setattr(device, "gpu_ok", lambda n: n == "mps")
    assert device.pick_device("auto").type == "cpu"
    assert device.pick_device("gpu").type == "mps"


def test_missing_gpu_warns_and_falls_back(monkeypatch):
    monkeypatch.setattr(device, "gpu_ok", lambda n: False)
    with pytest.warns(UserWarning, match="using the CPU"):
        assert device.pick_device("cuda").type == "cpu"


def test_environment_wins_and_bad_names_fail(monkeypatch):
    monkeypatch.setenv(device.ENV, "cpu")
    assert device.pick_device("cuda").type == "cpu"
    monkeypatch.setenv(device.ENV, "tpu")
    with pytest.raises(ValueError, match="unknown device"):
        device.pick_device()


def test_fit_on_gpu_matches_cpu(line_task):
    if not device.gpu_ok("cuda"):
        pytest.skip("no working NVIDIA GPU")

    def run(where):
        cfg = gp.TrainConfig(seed=0, max_epochs=5, device=where)
        return gp.fit(gp.build_model("gated", line_task), line_task, cfg)

    a, b = run("cpu"), run("cuda")
    assert device.device_of(b.model) == torch.device("cpu")
    assert np.allclose(a.predictions["test"]["y"], b.predictions["test"]["y"], atol=1e-2)
