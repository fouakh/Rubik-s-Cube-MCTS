"""
Tests unitaires pour deepcube.search.
"""

import os
import sys

import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepcube.cube import Cube, Move, INVERSE_MOVE
from deepcube.model import DeepCubeNet
from deepcube.search import solve


DEVICE = torch.device("cpu")


@pytest.fixture
def model():
    return DeepCubeNet().to(DEVICE)


# ---------------------------------------------------------------------------
# Cube à 1 mouvement de la solution
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("move", [
    Move.U_CW, Move.D_CW, Move.F_CW, Move.B_CW, Move.R_CW, Move.L_CW,
])
def test_solve_one_move(model, move):
    """Un cube à 1 mouvement doit être résolu en ≤ 1 simulation."""
    cube = Cube()
    cube.rotate(move)
    assert not cube.is_solved()

    # Le mouvement inverse est parmi les 12 — le réseau étant aléatoire,
    # on donne un budget généreux mais la solution doit être de longueur 1.
    solution = solve(cube, model, device=DEVICE, max_simulations=200, c=0.5)

    assert solution is not None, f"Cube à 1 coup non résolu pour {move}"
    assert len(solution) == 1
    assert solution[0] == INVERSE_MOVE[move]

    # Vérification fonctionnelle
    for m in solution:
        cube.rotate(m)
    assert cube.is_solved()


# ---------------------------------------------------------------------------
# Solution valide (cube quelconque)
# ---------------------------------------------------------------------------

def test_solution_is_valid(model):
    """La séquence retournée doit effectivement résoudre le cube."""
    cube = Cube()
    cube.scramble(3)

    solution = solve(cube, model, device=DEVICE, max_simulations=500, c=0.5)

    if solution is None:
        pytest.skip("Non résolu dans le budget (réseau non entraîné)")

    original = cube.copy()
    for m in solution:
        cube.rotate(m)
    assert cube.is_solved(), "La solution proposée ne résout pas le cube"


# ---------------------------------------------------------------------------
# Budget épuisé → None
# ---------------------------------------------------------------------------

def test_returns_none_when_budget_exhausted(model):
    """Avec un budget de 0 simulations, solve() doit retourner None."""
    cube = Cube()
    cube.scramble(10)
    result = solve(cube, model, device=DEVICE, max_simulations=0, c=0.5)
    assert result is None
