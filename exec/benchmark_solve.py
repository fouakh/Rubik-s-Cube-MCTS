# Benchmark taux de résolution par profondeur de mélange.
#
# Usage :
#   python exec/benchmark_solve.py --checkpoint data/model_XXXXXXXX.pt \
#       [--max-depth 20] [--n-cubes 100] [--max-simulations 1000] \
#       [--c 0.5] [--device cpu] [--output data/benchmark.csv] [--seed 42]
#
# Produit un CSV avec colonnes :
#   depth, solve_rate, solved, n_cubes, avg_solution_length, median_solution_length

import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepcube.cube import Cube          # noqa: E402
from deepcube.model import DeepCubeNet  # noqa: E402
from deepcube.search import solve       # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark taux de résolution MCTS par profondeur"
    )
    parser.add_argument("--checkpoint",      required=True,
                        help="Chemin vers le fichier .pt du modèle")
    parser.add_argument("--max-depth",       type=int, default=20,
                        help="Profondeur maximale testée (défaut : 20)")
    parser.add_argument("--n-cubes",         type=int, default=100,
                        help="Cubes testés par profondeur (défaut : 100)")
    parser.add_argument("--max-simulations", type=int, default=1000,
                        help="Budget MCTS par cube (défaut : 1000)")
    parser.add_argument("--c",               type=float, default=0.5,
                        help="Constante d'exploration PUCT (défaut : 0.5)")
    parser.add_argument("--device",          type=str, default="cpu")
    parser.add_argument("--output",          type=str, default=None,
                        help="Chemin du CSV de sortie (défaut : data/benchmark_<ckpt>.csv)")
    parser.add_argument("--seed",            type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    model = DeepCubeNet().to(device)
    model.load(args.checkpoint, device=device)
    model.eval()

    if args.output is None:
        os.makedirs("data", exist_ok=True)
        ckpt_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        args.output = f"data/benchmark_{ckpt_stem}.csv"

    print(
        f"Checkpoint : {args.checkpoint}\n"
        f"Budget     : {args.max_simulations} sims | {args.n_cubes} cubes/profondeur\n"
        f"Profondeur : 1 → {args.max_depth}\n"
    )

    rows = []
    for depth in range(1, args.max_depth + 1):
        solved_count = 0
        lengths: list[int] = []

        for _ in range(args.n_cubes):
            cube = Cube()
            cube.scramble(depth)
            solution = solve(
                cube, model,
                device=device,
                max_simulations=args.max_simulations,
                c=args.c,
            )
            if solution is not None:
                solved_count += 1
                lengths.append(len(solution))

        rate = solved_count / args.n_cubes
        avg_len = float(np.mean(lengths)) if lengths else float("nan")
        med_len = float(np.median(lengths)) if lengths else float("nan")

        rows.append({
            "depth":                   depth,
            "solve_rate":              round(rate, 4),
            "solved":                  solved_count,
            "n_cubes":                 args.n_cubes,
            "avg_solution_length":     round(avg_len, 2),
            "median_solution_length":  round(med_len, 2),
        })
        print(
            f"Depth {depth:2d}: {solved_count:3d}/{args.n_cubes}"
            f" ({rate * 100:5.1f}%)"
            f" | avg_len={avg_len:.1f}"
            f" | med_len={med_len:.1f}"
        )

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n→ Résultats sauvegardés : {args.output}")


if __name__ == "__main__":
    main()
