"""
Solveur MCTS (Monte Carlo Tree Search) guidé par le réseau.
Port de: cpp_original/exec/search_cube.cc

Formule PUCT (papier) :
  U(s,a) = c * P(s,a) * sqrt(ΣN(s)) / (1 + N(s,a))
  Q(s,a) = W(s,a)   [L(s,a) = 0 dans le C++ original, idem ici]
  a* = argmax_a [ U(s,a) + Q(s,a) ]

Amélioration vs C++ : après résolution, BFS sur l'arbre pour extraire le
chemin le plus court (le C++ retourne simplement le dernier chemin MCTS).
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from deepcube.cube import Cube, Move, N_MOVES
from deepcube.model import DeepCubeNet


# ---------------------------------------------------------------------------
# Nœud MCTS
# ---------------------------------------------------------------------------

class Node:
    """
    Nœud de l'arbre MCTS.

    Attributs (un scalaire ou tableau par mouvement) :
      N  : nombre de visites
      W  : valeur maximale observée (backup max, comme dans le papier)
      P  : probabilités a priori (softmax du réseau)
      children : liste de 12 Node enfants (None = non encore créé)
      is_visited : True si le nœud a déjà été développé
      is_solved  : True si cet état est le cube résolu
    """
    __slots__ = ("is_visited", "is_solved", "N", "W", "P", "children")

    def __init__(self) -> None:
        self.is_visited = False
        self.is_solved = False
        self.N = np.zeros(N_MOVES, dtype=np.int32)
        self.W = np.zeros(N_MOVES, dtype=np.float32)
        self.P = np.zeros(N_MOVES, dtype=np.float32)
        self.children: list[Node | None] = [None] * N_MOVES


# ---------------------------------------------------------------------------
# Simulation MCTS (itérative, évite la limite de récursion Python)
# ---------------------------------------------------------------------------

def _simulate(
    root: Node,
    cube_init: Cube,
    model: DeepCubeNet,
    device: torch.device,
    c: float,
) -> bool:
    """
    Une simulation MCTS depuis la racine.

    Retourne True si un état résolu a été atteint.
    """
    path: list[tuple[Node, int]] = []
    cube = cube_init.copy()
    node = root

    # --- Phase de sélection : descendre dans l'arbre ---
    while node.is_visited:
        sum_N = int(node.N.sum())
        U = c * node.P * np.sqrt(sum_N) / (1 + node.N)
        move_idx = int(np.argmax(U + node.W))

        path.append((node, move_idx))
        cube.rotate(Move(move_idx))

        # Vérification immédiate : ce mouvement résout-il le cube ?
        if cube.is_solved():
            child = node.children[move_idx]
            if child is None:
                child = Node()
                node.children[move_idx] = child
            child.is_solved = True
            _backprop(path, 1.0)
            return True

        child = node.children[move_idx]
        if child is None:
            # Ne devrait pas arriver après init_params, mais garde-fou
            child = Node()
            node.children[move_idx] = child
        node = child

    # --- Phase d'expansion : premier passage sur ce nœud ---
    node.is_visited = True
    for i in range(N_MOVES):
        if node.children[i] is None:
            node.children[i] = Node()

    # Évaluation par le réseau
    state_t = torch.tensor(
        cube.get_state(), dtype=torch.float32, device=device
    ).unsqueeze(0)  # (1, 480)

    model.eval()
    with torch.no_grad():
        value, policy_logits = model(state_t)

    pred_value = value.item()
    node.P = F.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()
    node.W[:] = pred_value  # initialisation W à la valeur prédite (comme C++)

    _backprop(path, pred_value)
    return False


def _backprop(path: list[tuple[Node, int]], value: float) -> None:
    """Remonte la valeur dans l'arbre (backup max + incrémente N)."""
    for node, move_idx in reversed(path):
        node.W[move_idx] = max(float(node.W[move_idx]), value)
        node.N[move_idx] += 1


# ---------------------------------------------------------------------------
# BFS pour extraire le chemin le plus court
# ---------------------------------------------------------------------------

def _bfs_shortest_path(root: Node) -> list[Move] | None:
    """
    BFS sur l'arbre construit pour trouver le chemin le plus court
    de la racine jusqu'à un nœud marqué is_solved.
    """
    queue: deque[tuple[Node, list[Move]]] = deque([(root, [])])
    visited: set[int] = {id(root)}

    while queue:
        node, path = queue.popleft()
        for move_idx in range(N_MOVES):
            child = node.children[move_idx]
            if child is None:
                continue
            new_path = path + [Move(move_idx)]
            if child.is_solved:
                return new_path
            if id(child) not in visited and child.is_visited:
                visited.add(id(child))
                queue.append((child, new_path))

    return None


# ---------------------------------------------------------------------------
# Interface publique
# ---------------------------------------------------------------------------

def solve(
    cube: Cube,
    model: DeepCubeNet,
    device: torch.device | str = "cpu",
    max_simulations: int = 1000,
    c: float = 0.5,
    max_solution_length: int | None = None,
) -> list[Move] | None:
    """
    Tente de résoudre `cube` par MCTS guidé par `model`.

    Args:
        cube:                état mélangé à résoudre (non modifié).
        model:               réseau entraîné.
        device:              dispositif PyTorch.
        max_simulations:     nombre maximal de simulations MCTS.
        c:                   constante d'exploration PUCT.
        max_solution_length: arrêt précoce — stoppe la recherche dès qu'une
                             solution de longueur ≤ cette valeur est trouvée.
                             None = stoppe à la première solution trouvée
                             (comportement par défaut).

    Returns:
        Séquence de Move menant à l'état résolu (la plus courte trouvée),
        ou None si non résolu dans le budget.
    """
    if isinstance(device, str):
        device = torch.device(device)

    root = Node()
    best_solution: list[Move] | None = None
    for _ in range(max_simulations):
        solved = _simulate(root, cube, model, device, c)
        if solved:
            solution = _bfs_shortest_path(root)
            if solution is not None:
                if best_solution is None or len(solution) < len(best_solution):
                    best_solution = solution
                # Arrêt précoce : solution assez courte ou pas de contrainte
                if max_solution_length is None or len(best_solution) <= max_solution_length:
                    return best_solution
                # Sinon : continuer à chercher une solution plus courte

    return best_solution
