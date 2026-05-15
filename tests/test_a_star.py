"""Tests for A* planner."""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from planning.graph.a_star import AStarPlanner


def make_empty_grid(w=100, h=100):
    return np.zeros((h, w), dtype=bool)


class TestAStar:
    def test_straight_path(self):
        grid = make_empty_grid()
        planner = AStarPlanner(grid, resolution=1.0)
        path = planner.plan((0, 0), (10, 0))
        assert len(path) > 0
        assert abs(path[-1][0] - 10.0) < 1.5

    def test_no_path_when_blocked(self):
        grid = make_empty_grid(50, 50)
        grid[:, 25] = True  # vertical wall
        planner = AStarPlanner(grid, resolution=1.0)
        path = planner.plan((0, 25), (49, 25))
        assert len(path) == 0

    def test_path_avoids_obstacle(self):
        grid = make_empty_grid(50, 50)
        grid[20:30, 20:30] = True  # square obstacle
        planner = AStarPlanner(grid, resolution=1.0)
        path = planner.plan((0, 24), (49, 24))
        assert len(path) > 0
        # Verify path doesn't go through obstacle
        for x, y in path:
            gx, gy = int(x), int(y)
            assert not grid[gy, gx], f"Path goes through obstacle at ({gx},{gy})"

    def test_diagonal_path(self):
        grid = make_empty_grid()
        planner = AStarPlanner(grid, resolution=1.0)
        path = planner.plan((0, 0), (10, 10))
        assert len(path) > 0
        assert abs(path[-1][0] - 10.0) < 1.5
        assert abs(path[-1][1] - 10.0) < 1.5

    def test_same_start_goal(self):
        grid = make_empty_grid()
        planner = AStarPlanner(grid, resolution=1.0)
        path = planner.plan((5, 5), (5, 5))
        # Should return immediately (trivial path)
        assert isinstance(path, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
