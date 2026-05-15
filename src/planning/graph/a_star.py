"""A* path planning on a 2D occupancy grid."""
import heapq
import math
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass(order=True)
class Node:
    f: float
    x: int = field(compare=False)
    y: int = field(compare=False)
    g: float = field(compare=False, default=0.0)
    parent: Optional['Node'] = field(compare=False, default=None)


class AStarPlanner:
    DIRECTIONS = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)),
    ]

    def __init__(self, grid: np.ndarray, resolution: float = 0.5):
        """
        grid: 2D boolean array, True = obstacle
        resolution: meters per cell
        """
        self.grid = grid
        self.resolution = resolution
        self.height, self.width = grid.shape

    def plan(self, start_xy: tuple[float, float],
             goal_xy: tuple[float, float]) -> list[tuple[float, float]]:
        """Plan path from start to goal in world coordinates (meters)."""
        sx, sy = self._world_to_grid(start_xy)
        gx, gy = self._world_to_grid(goal_xy)

        if not self._valid(sx, sy) or not self._valid(gx, gy):
            return []

        open_heap = []
        start_node = Node(f=self._h(sx, sy, gx, gy), x=sx, y=sy, g=0.0)
        heapq.heappush(open_heap, start_node)

        visited = {}
        best_g = {(sx, sy): 0.0}

        while open_heap:
            curr = heapq.heappop(open_heap)

            if (curr.x, curr.y) == (gx, gy):
                return self._reconstruct(curr)

            if (curr.x, curr.y) in visited:
                continue
            visited[(curr.x, curr.y)] = True

            for dx, dy, cost in self.DIRECTIONS:
                nx, ny = curr.x + dx, curr.y + dy
                if not self._valid(nx, ny) or self.grid[ny, nx]:
                    continue
                ng = curr.g + cost
                if (nx, ny) not in best_g or ng < best_g[(nx, ny)]:
                    best_g[(nx, ny)] = ng
                    h = self._h(nx, ny, gx, gy)
                    heapq.heappush(open_heap, Node(ng + h, nx, ny, ng, curr))

        return []  # No path found

    def _h(self, x1, y1, x2, y2) -> float:
        return math.hypot(x2 - x1, y2 - y1)

    def _valid(self, x, y) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _world_to_grid(self, xy: tuple[float, float]) -> tuple[int, int]:
        return (int(xy[0] / self.resolution), int(xy[1] / self.resolution))

    def _grid_to_world(self, x: int, y: int) -> tuple[float, float]:
        return (x * self.resolution, y * self.resolution)

    def _reconstruct(self, node: Node) -> list[tuple[float, float]]:
        path = []
        curr = node
        while curr is not None:
            path.append(self._grid_to_world(curr.x, curr.y))
            curr = curr.parent
        return list(reversed(path))
