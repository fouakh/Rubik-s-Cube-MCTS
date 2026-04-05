"""
Rubik's Cube 3x3 environment.
Port of cpp_original/src/cube.cc + include/cube.h

Représentation interne : tableau de 48 entiers (labels des stickers).
  - labels[i] = i  →  état résolu
  - Chaque rotation est une permutation de 5 cycles de 4 positions.

Encodage réseau : vecteur one-hot de dimension 480 (20 cubies × 24 orientations).
  - 8 coins  : cubie i → row i,      col = labels[i]        (0-23)
  - 12 arêtes: cubie i → row i,      col = labels[i+16]-24  (0-23)
"""

from __future__ import annotations

import numpy as np
from enum import IntEnum

N_MOVES = 12
STATE_SIZE = 20 * 24  # 480


class Move(IntEnum):
    U_CC = 0
    U_CW = 1
    D_CC = 2
    D_CW = 3
    F_CC = 4
    F_CW = 5
    B_CC = 6
    B_CW = 7
    R_CC = 8
    R_CW = 9
    L_CC = 10
    L_CW = 11


# Cycles de permutation pour chaque face (5 cycles de 4 positions).
# Transcrits directement depuis cube.cc.
_CYCLES: dict[Move, list[tuple[int, int, int, int]]] = {
    Move.U_CW: [(0,1,3,2),(24,26,27,25),(13,11,9,22),(38,37,36,47),(12,10,8,23)],
    Move.D_CW: [(4,5,7,6),(30,32,33,31),(14,16,18,21),(43,44,45,46),(15,17,19,20)],
    Move.F_CW: [(10,11,17,16),(37,29,44,28),(2,12,5,15),(27,41,30,40),(3,18,4,9)],
    Move.B_CW: [(20,21,23,22),(46,35,47,34),(6,19,1,8),(33,42,24,39),(7,13,0,14)],
    Move.R_CW: [(12,13,19,18),(38,42,45,41),(11,1,21,5),(29,26,35,32),(17,3,23,7)],
    Move.L_CW: [(8,9,15,14),(36,40,43,39),(10,4,20,0),(28,31,34,25),(16,6,22,2)],
}
# Les mouvements CC partagent les mêmes cycles que leur inverse CW.
_CYCLES[Move.U_CC] = _CYCLES[Move.U_CW]
_CYCLES[Move.D_CC] = _CYCLES[Move.D_CW]
_CYCLES[Move.F_CC] = _CYCLES[Move.F_CW]
_CYCLES[Move.B_CC] = _CYCLES[Move.B_CW]
_CYCLES[Move.R_CC] = _CYCLES[Move.R_CW]
_CYCLES[Move.L_CC] = _CYCLES[Move.L_CW]

# Mouvement inverse de chaque mouvement.
INVERSE_MOVE: dict[Move, Move] = {
    Move.U_CC: Move.U_CW, Move.U_CW: Move.U_CC,
    Move.D_CC: Move.D_CW, Move.D_CW: Move.D_CC,
    Move.F_CC: Move.F_CW, Move.F_CW: Move.F_CC,
    Move.B_CC: Move.B_CW, Move.B_CW: Move.B_CC,
    Move.R_CC: Move.R_CW, Move.R_CW: Move.R_CC,
    Move.L_CC: Move.L_CW, Move.L_CW: Move.L_CC,
}

_CW_MOVES = {Move.U_CW, Move.D_CW, Move.F_CW, Move.B_CW, Move.R_CW, Move.L_CW}

_SOLVED = np.arange(48, dtype=np.int32)


class Cube:
    """
    Rubik's Cube 3x3.

    L'état interne est un tableau numpy de 48 entiers.
    En état résolu : labels[i] == i pour tout i.
    """

    def __init__(self) -> None:
        self.labels = _SOLVED.copy()

    def copy(self) -> Cube:
        c = Cube()
        c.labels = self.labels.copy()
        return c

    # ------------------------------------------------------------------
    # État
    # ------------------------------------------------------------------

    def is_solved(self) -> bool:
        return bool(np.array_equal(self.labels, _SOLVED))

    def reset(self) -> None:
        self.labels = _SOLVED.copy()

    # ------------------------------------------------------------------
    # Rotations
    # ------------------------------------------------------------------

    def rotate(self, move: Move) -> None:
        """Applique un mouvement en place."""
        cycles = _CYCLES[move]
        if move in _CW_MOVES:
            # rotate_forward : new[0]=old[3], new[1]=old[0], new[2]=old[1], new[3]=old[2]
            for a, b, c, d in cycles:
                tmp = self.labels[d]
                self.labels[d] = self.labels[c]
                self.labels[c] = self.labels[b]
                self.labels[b] = self.labels[a]
                self.labels[a] = tmp
        else:
            # rotate_backward : new[0]=old[1], new[1]=old[2], new[2]=old[3], new[3]=old[0]
            for a, b, c, d in cycles:
                tmp = self.labels[a]
                self.labels[a] = self.labels[b]
                self.labels[b] = self.labels[c]
                self.labels[c] = self.labels[d]
                self.labels[d] = tmp

    def is_solved_after(self, move: Move) -> bool:
        """Vérifie si appliquer move résoudrait le cube (sans modifier l'état)."""
        self.rotate(move)
        solved = self.is_solved()
        self.rotate(INVERSE_MOVE[move])
        return solved

    # ------------------------------------------------------------------
    # Encodage pour le réseau
    # ------------------------------------------------------------------

    def get_state(self) -> np.ndarray:
        """
        Retourne le vecteur one-hot 480D pour le réseau de neurones.

        Layout : 20 blocs de 24 dimensions.
          - Blocs 0-7  : coins  → col = labels[i]       ∈ [0, 23]
          - Blocs 8-19 : arêtes → col = labels[i+16]-24 ∈ [0, 23]
        """
        state = np.zeros(STATE_SIZE, dtype=np.float32)
        indices = np.empty(20, dtype=np.int32)
        indices[:8]  = np.arange(8) * 24 + self.labels[:8]
        indices[8:]  = np.arange(8, 20) * 24 + self.labels[24:36] - 24
        state[indices] = 1.0
        return state

    def get_state_after(self, move: Move) -> np.ndarray:
        """Retourne l'encodage de l'état qui résulterait de move (sans modifier l'état)."""
        self.rotate(move)
        state = self.get_state()
        self.rotate(INVERSE_MOVE[move])
        return state

    def get_state_and_solved_after(self, move: Move) -> tuple[np.ndarray, bool]:
        """
        Retourne (encodage, is_solved) après move, en une seule paire rotate/unrotate.
        Remplace l'appel séparé de get_state_after + is_solved_after.
        """
        self.rotate(move)
        state = self.get_state()
        solved = self.is_solved()
        self.rotate(INVERSE_MOVE[move])
        return state, solved

    # ------------------------------------------------------------------
    # Mélange
    # ------------------------------------------------------------------

    def scramble(self, n: int) -> list[Move]:
        """
        Applique n mouvements aléatoires.
        Retourne la séquence de mouvements appliqués.
        """
        moves = [Move(np.random.randint(N_MOVES)) for _ in range(n)]
        for move in moves:
            self.rotate(move)
        return moves
