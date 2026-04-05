# Point d'entrée CLI — Solveur MCTS
# Équivalent de cpp_original/exec/search_cube.cc
#
# Usage :
#   python exec/search_cube.py --checkpoint data/model_XXXXXXXX.pt
#                              [--scramble 6] [--max-simulations 1000] [--c 0.5]

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from deepcube.cube import Cube, Move
from deepcube.model import DeepCubeNet
from deepcube.search import solve


MOVE_STR = {
    Move.U_CC: "U'", Move.U_CW: "U",
    Move.D_CC: "D'", Move.D_CW: "D",
    Move.F_CC: "F'", Move.F_CW: "F",
    Move.B_CC: "B'", Move.B_CW: "B",
    Move.R_CC: "R'", Move.R_CW: "R",
    Move.L_CC: "L'", Move.L_CW: "L",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Solveur MCTS DeepCube")
    parser.add_argument("--checkpoint",       type=str, required=True,
                        help="Chemin vers le fichier .pt du modèle entraîné")
    parser.add_argument("--scramble",         type=int, default=6,
                        help="Nombre de mouvements aléatoires pour mélanger")
    parser.add_argument("--max-simulations",  type=int, default=1000)
    parser.add_argument("--c",                type=float, default=0.5,
                        help="Constante d'exploration PUCT")
    parser.add_argument("--device",           type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Chargement du modèle
    model = DeepCubeNet().to(device)
    model.load(args.checkpoint, device=device)
    model.eval()

    # Mélange
    cube = Cube()
    scramble_moves = cube.scramble(args.scramble)
    print("Mélange :", " ".join(MOVE_STR[m] for m in scramble_moves))

    # Résolution
    solution = solve(
        cube,
        model,
        device=device,
        max_simulations=args.max_simulations,
        c=args.c,
    )

    if solution is None:
        print(f"Échec : cube non résolu en {args.max_simulations} simulations.")
        sys.exit(1)

    print(f"Solution ({len(solution)} coups) :", " ".join(MOVE_STR[m] for m in solution))

    # Vérification
    for move in solution:
        cube.rotate(move)
    assert cube.is_solved(), "BUG : la solution proposée ne résout pas le cube !"


if __name__ == "__main__":
    main()
