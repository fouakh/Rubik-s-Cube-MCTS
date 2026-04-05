# Point d'entrée CLI — Entraînement ADI
# Équivalent de cpp_original/exec/trainer_cube.cc
#
# Usage :
#   python exec/train_cube.py [--iterations 2000000] [--k 100] [--l 25] [--device cuda]

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepcube.train import train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement ADI du DeepCube")
    parser.add_argument("--iterations",       type=int, default=2_000_000)
    parser.add_argument("--k",                type=int, default=100,
                        help="Cubes générés par itération")
    parser.add_argument("--l",                type=int, default=25,
                        help="Profondeur de mélange maximale")
    parser.add_argument("--l-min",            type=int, default=1,
                        help="Profondeur de mélange minimale (défaut : 1,"
                             " recommandé papier : 4)")
    parser.add_argument("--device",           type=str, default="cpu")
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--buffer-size", type=int, default=25_000,
                        help="Taille du replay buffer (en samples)")
    parser.add_argument("--target-update-every", type=int, default=100,
                        help="Fréquence de synchro du réseau cible (en itérations)")
    parser.add_argument("--pretrain-epochs", type=int, default=0,
                        help="Epochs de pré-entraînement supervisé avant l'ADI"
                             " (0 = désactivé, recommandé : 1000)")
    parser.add_argument("--mcts-every", type=int, default=0,
                        help="Fréquence (en itérations) d'exploitation des trajectoires"
                             " MCTS (0 = désactivé, recommandé : 100)")
    parser.add_argument("--mcts-k", type=int, default=10,
                        help="Cubes à résoudre par run MCTS (défaut : 10)")
    parser.add_argument("--mcts-scramble-min", type=int, default=1,
                        help="Profondeur minimale de mélange pour le MCTS (défaut : 1)")
    parser.add_argument("--mcts-scramble-max", type=int, default=6,
                        help="Profondeur maximale de mélange pour le MCTS (défaut : 6)")
    parser.add_argument("--mcts-simulations", type=int, default=100,
                        help="Budget MCTS par cube (défaut : 100)")
    parser.add_argument("--mcts-c", type=float, default=0.5,
                        help="Constante d'exploration PUCT pour le MCTS (défaut : 0.5)")
    parser.add_argument("--log-csv", type=str, default=None,
                        help="Chemin du fichier CSV de logging des losses (ex: data/run.csv)")
    args = parser.parse_args()

    train(
        iterations=args.iterations,
        k=args.k,
        l=args.l,
        l_min=args.l_min,
        device_str=args.device,
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
        buffer_size=args.buffer_size,
        target_update_every=args.target_update_every,
        pretrain_epochs=args.pretrain_epochs,
        mcts_every=args.mcts_every,
        mcts_k=args.mcts_k,
        mcts_scramble_min=args.mcts_scramble_min,
        mcts_scramble_max=args.mcts_scramble_max,
        mcts_simulations=args.mcts_simulations,
        mcts_c=args.mcts_c,
        log_csv=args.log_csv,
    )


if __name__ == "__main__":
    main()
