#!/usr/bin/env python3
"""Benchmark A* vs Frenet planner on standard scenarios."""
import time
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from planning.graph.a_star import AStarPlanner
from planning.lattice.frenet_planner import FrenetPlanner, FrenetState


def benchmark_astar(n_trials: int = 100) -> dict:
    grid = np.zeros((200, 200), dtype=bool)
    grid[80:120, 80:120] = True  # obstacle

    planner = AStarPlanner(grid, resolution=0.5)
    latencies = []

    for _ in range(n_trials):
        t0 = time.perf_counter()
        path = planner.plan((0.0, 50.0), (99.5, 50.0))
        latencies.append((time.perf_counter() - t0) * 1000)

    return {
        "name": "A*",
        "mean_ms": np.mean(latencies),
        "p95_ms": np.percentile(latencies, 95),
        "path_found": len(path) > 0,
    }


def benchmark_frenet(n_trials: int = 100) -> dict:
    planner = FrenetPlanner(target_speed=8.0, horizon=5.0, d_samples=5, v_samples=5)
    state = FrenetState(s=0, s_dot=8.0, s_ddot=0, d=0, d_dot=0, d_ddot=0)
    latencies = []
    successes = 0

    for _ in range(n_trials):
        t0 = time.perf_counter()
        traj = planner.plan(state, np.array([]), np.array([]), obstacles=[])
        latencies.append((time.perf_counter() - t0) * 1000)
        if traj is not None:
            successes += 1

    return {
        "name": "Frenet",
        "mean_ms": np.mean(latencies),
        "p95_ms": np.percentile(latencies, 95),
        "success_rate": successes / n_trials,
    }


def main():
    print("=" * 50)
    print("Planner Benchmark")
    print("=" * 50)

    results = [benchmark_astar(), benchmark_frenet()]
    print(f"\n{'Planner':<12} {'Mean [ms]':>10} {'P95 [ms]':>10}")
    print("-" * 35)
    for r in results:
        print(f"{r['name']:<12} {r['mean_ms']:>10.2f} {r['p95_ms']:>10.2f}")


if __name__ == "__main__":
    main()
