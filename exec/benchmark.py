"""
Benchmark du temps d'entraînement par itération ADI.
Compare CPU vs GPU et projette la durée totale.

Usage :
    micromamba run -n deepcube python exec/benchmark.py [--n-iters 10] [--k 100] [--l 25]
"""

from __future__ import annotations

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from deepcube.train import _generate_batch, _train_step
from deepcube.model import DeepCubeNet


def benchmark(device_str: str, k: int, l: int, n_iters: int, warmup: int = 2) -> float:
    """Retourne le temps moyen par itération (secondes)."""
    device = torch.device(device_str)
    model = DeepCubeNet().to(device)
    optimizer = torch.optim.RMSprop(model.parameters())

    print(f"\n{'='*55}")
    print(f"Device : {device_str.upper()}", end="")
    if device_str == "cuda":
        print(f"  ({torch.cuda.get_device_name(0)})", end="")
    print(f"\nParams : k={k}, l={l}  →  {k*l} samples/iter  ({k*l*12} fwd/iter batché)")
    print(f"{'='*55}")

    print(f"Warmup ({warmup} iters)...", end=" ", flush=True)
    for _ in range(warmup):
        s, tv, tp, w, _ = _generate_batch(model, device, k, l)
        _train_step(model, optimizer, s, tv, tp, w, device)
    if device_str == "cuda":
        torch.cuda.synchronize()
    print("ok")

    times: list[float] = []
    for i in range(1, n_iters + 1):
        t0 = time.perf_counter()
        s, tv, tp, w, _ = _generate_batch(model, device, k, l)
        _train_step(model, optimizer, s, tv, tp, w, device)
        if device_str == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        print(f"  Iter {i:3d}/{n_iters} : {elapsed:.3f}s")

    avg = sum(times) / len(times)
    total_2M = 2_000_000 * avg

    print(f"\nMoyenne        : {avg:.3f}s/iter")
    print(f"Total 2M iters : {total_2M/3600:.1f}h  ({total_2M/3600/24:.1f} jours)")
    return avg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--k",       type=int, default=100)
    parser.add_argument("--l",       type=int, default=25)
    args = parser.parse_args()

    results: dict[str, float] = {}

    if torch.cuda.is_available():
        results["cuda"] = benchmark("cuda", args.k, args.l, args.n_iters)
    else:
        print("CUDA non disponible — benchmark GPU ignoré.")

    results["cpu"] = benchmark("cpu", args.k, args.l, args.n_iters)

    if len(results) == 2:
        speedup = results["cpu"] / results["cuda"]
        print(f"\n{'='*55}")
        print(f"Accélération GPU : x{speedup:.1f}")


if __name__ == "__main__":
    main()
