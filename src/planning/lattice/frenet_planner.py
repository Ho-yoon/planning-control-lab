"""Frenet frame trajectory planner for lane following and lane changing."""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class FrenetState:
    s: float    # longitudinal position along reference
    s_dot: float
    s_ddot: float
    d: float    # lateral offset from reference
    d_dot: float
    d_ddot: float


@dataclass
class Trajectory:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    v: np.ndarray
    a: np.ndarray
    jerk: np.ndarray
    cost: float = float('inf')


class FrenetPlanner:
    def __init__(
        self,
        dt: float = 0.1,
        horizon: float = 5.0,
        d_samples: int = 5,
        d_range: float = 2.0,
        v_samples: int = 5,
        target_speed: float = 8.0,
        w_lateral: float = 1.0,
        w_speed: float = 0.5,
        w_jerk: float = 0.1,
        max_speed: float = 15.0,
        max_accel: float = 3.0,
        max_curvature: float = 0.5,
    ):
        self.dt = dt
        self.T = horizon
        self.d_samples = d_samples
        self.d_range = d_range
        self.v_samples = v_samples
        self.target_speed = target_speed
        self.w_lat = w_lateral
        self.w_spd = w_speed
        self.w_jrk = w_jerk
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.max_curv = max_curvature

    def plan(self, frenet_state: FrenetState, ref_x: np.ndarray,
             ref_y: np.ndarray, obstacles: list[tuple[float, float]]) -> Optional[Trajectory]:
        """Sample trajectories in Frenet space and select lowest-cost feasible one."""
        best = None
        best_cost = float('inf')

        d_targets = np.linspace(-self.d_range, self.d_range, self.d_samples)
        v_targets = np.linspace(
            max(0, self.target_speed - 2),
            min(self.max_speed, self.target_speed + 2),
            self.v_samples
        )

        for d_f in d_targets:
            for v_f in v_targets:
                traj = self._generate_trajectory(frenet_state, d_f, v_f)
                if traj is None:
                    continue
                if not self._check_feasible(traj):
                    continue
                if self._check_collision(traj, obstacles):
                    continue
                cost = self._compute_cost(traj, d_f, v_f)
                if cost < best_cost:
                    best_cost = cost
                    best = traj
                    best.cost = cost

        return best

    def _generate_trajectory(self, state: FrenetState, d_f: float, v_f: float) -> Optional[Trajectory]:
        t = np.arange(0, self.T, self.dt)
        n = len(t)

        # Quintic polynomial for lateral (d)
        d = self._quintic_poly(t, state.d, state.d_dot, state.d_ddot, d_f, 0, 0)
        d_dot = np.gradient(d, self.dt)
        d_ddot = np.gradient(d_dot, self.dt)

        # Quartic polynomial for longitudinal (s)
        s = self._quartic_poly(t, state.s, state.s_dot, state.s_ddot, v_f, 0)
        s_dot = np.gradient(s, self.dt)
        s_ddot = np.gradient(s_dot, self.dt)

        # Convert Frenet → Cartesian (simplified: assume straight reference)
        x = s + np.zeros(n)
        y = d + np.zeros(n)
        yaw = np.arctan2(np.gradient(y, self.dt), np.gradient(x, self.dt))
        v = np.hypot(np.gradient(x, self.dt), np.gradient(y, self.dt))
        a = np.gradient(v, self.dt)
        jerk = np.gradient(a, self.dt)

        return Trajectory(t=t, x=x, y=y, yaw=yaw, v=v, a=a, jerk=jerk)

    def _quintic_poly(self, t, x0, x0d, x0dd, xf, xfd, xfdd) -> np.ndarray:
        T = t[-1]
        A = np.array([
            [T**3,    T**4,    T**5],
            [3*T**2,  4*T**3,  5*T**4],
            [6*T,     12*T**2, 20*T**3],
        ])
        b = np.array([xf - x0 - x0d*T - 0.5*x0dd*T**2,
                      xfd - x0d - x0dd*T,
                      xfdd - x0dd])
        try:
            c3, c4, c5 = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return np.zeros_like(t)
        return x0 + x0d*t + 0.5*x0dd*t**2 + c3*t**3 + c4*t**4 + c5*t**5

    def _quartic_poly(self, t, x0, x0d, x0dd, xfd, xfdd) -> np.ndarray:
        T = t[-1]
        A = np.array([[3*T**2, 4*T**3], [6*T, 12*T**2]])
        b = np.array([xfd - x0d - x0dd*T, xfdd - x0dd])
        try:
            c3, c4 = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return np.zeros_like(t)
        return x0 + x0d*t + 0.5*x0dd*t**2 + c3*t**3 + c4*t**4

    def _check_feasible(self, traj: Trajectory) -> bool:
        if np.any(traj.v > self.max_speed) or np.any(traj.v < -0.1):
            return False
        if np.any(np.abs(traj.a) > self.max_accel):
            return False
        return True

    def _check_collision(self, traj: Trajectory,
                          obstacles: list[tuple[float, float]],
                          safety_radius: float = 2.0) -> bool:
        for ox, oy in obstacles:
            dists = np.hypot(traj.x - ox, traj.y - oy)
            if np.any(dists < safety_radius):
                return True
        return False

    def _compute_cost(self, traj: Trajectory, d_f: float, v_f: float) -> float:
        lat_cost = d_f**2
        spd_cost = (v_f - self.target_speed)**2
        jrk_cost = float(np.mean(traj.jerk**2))
        return self.w_lat * lat_cost + self.w_spd * spd_cost + self.w_jrk * jrk_cost
