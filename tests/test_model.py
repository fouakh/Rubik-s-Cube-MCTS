"""
Tests unitaires pour deepcube.model.
"""

import os
import tempfile

import torch
import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepcube.model import DeepCubeNet
from deepcube.cube import STATE_SIZE, N_MOVES


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def model():
    return DeepCubeNet().to(DEVICE)


# ---------------------------------------------------------------------------
# Shapes de sortie
# ---------------------------------------------------------------------------

def test_output_shapes_single(model):
    x = torch.zeros(1, STATE_SIZE, device=DEVICE)
    value, policy = model(x)
    assert value.shape == (1, 1)
    assert policy.shape == (1, N_MOVES)


def test_output_shapes_batch(model):
    B = 16
    x = torch.zeros(B, STATE_SIZE, device=DEVICE)
    value, policy = model(x)
    assert value.shape == (B, 1)
    assert policy.shape == (B, N_MOVES)


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def test_model_on_device(model):
    p = next(model.parameters())
    assert p.device.type == DEVICE.type


# ---------------------------------------------------------------------------
# Save / load checkpoint
# ---------------------------------------------------------------------------

def test_save_load_roundtrip(model):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    try:
        model.save(path)
        model2 = DeepCubeNet().to(DEVICE)
        model2.load(path, device=DEVICE)
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)
    finally:
        os.unlink(path)
