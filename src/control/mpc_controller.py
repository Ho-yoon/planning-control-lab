"""Model Predictive Controller for autonomous vehicle lateral control."""
import numpy as np
from typing import Optional

try:
    import casadi as ca
    CASADI_AVAILABLE = True
except ImportError:
    CASADI_AVAILABLE = False


class MPCController:
    """
    Linear MPC for lateral control.
    State: [lateral_error, heading_error]
    Input: [steering_angle]
    Uses a kinematic bicycle model.
    """

    def __init__(
        self,
        wheelbase: float = 2.7,
        dt: float = 0.1,
        N: int = 20,
        Q: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None,
        max_steer: float = 0.6,
        max_steer_rate: float = 0.5,
    ):
        self.L = wheelbase
        self.dt = dt
        self.N = N
        self.Q = Q if Q is not None else np.diag([1.0, 0.5])
        self.R = R if R is not None else np.diag([0.1])
        self.max_steer = max_steer
        self.max_steer_rate = max_steer_rate

        if CASADI_AVAILABLE:
            self._build_solver()

    def _build_solver(self):
        """Build CasADi NLP for MPC."""
        opti = ca.Opti()

        X = opti.variable(2, self.N + 1)  # [e_y, e_psi]
        U = opti.variable(1, self.N)      # [delta]

        e0 = opti.parameter(2)
        v0 = opti.parameter()
        prev_u = opti.parameter()

        cost = 0
        for k in range(self.N):
            cost += ca.mtimes(X[:, k].T, ca.DM(self.Q) @ X[:, k])
            cost += ca.mtimes(U[:, k].T, ca.DM(self.R) @ U[:, k])

        # Terminal cost
        cost += ca.mtimes(X[:, self.N].T, ca.DM(10 * self.Q) @ X[:, self.N])

        opti.minimize(cost)

        # Dynamics constraints (linearized kinematic bicycle)
        for k in range(self.N):
            e_y   = X[0, k]
            e_psi = X[1, k]
            delta = U[0, k]
            v = v0

            opti.subject_to(X[0, k + 1] == e_y + v * ca.sin(e_psi) * self.dt)
            opti.subject_to(X[1, k + 1] == e_psi + (v / self.L) * delta * self.dt)

        # Input constraints
        opti.subject_to(opti.bounded(-self.max_steer, U, self.max_steer))
        for k in range(1, self.N):
            opti.subject_to(
                opti.bounded(-self.max_steer_rate * self.dt,
                             U[:, k] - U[:, k - 1],
                             self.max_steer_rate * self.dt))

        # Initial condition
        opti.subject_to(X[:, 0] == e0)

        opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
        opti.solver('ipopt', opts)

        self._opti = opti
        self._X = X
        self._U = U
        self._e0 = e0
        self._v0 = v0
        self._prev_u = prev_u

    def compute(self, lateral_error: float, heading_error: float,
                speed: float, prev_steer: float = 0.0) -> float:
        """Compute optimal steering angle."""
        if not CASADI_AVAILABLE:
            return self._fallback(lateral_error, heading_error, speed)

        try:
            self._opti.set_value(self._e0, [lateral_error, heading_error])
            self._opti.set_value(self._v0, max(speed, 0.5))
            self._opti.set_value(self._prev_u, prev_steer)
            sol = self._opti.solve()
            u_opt = float(sol.value(self._U)[0])
            return np.clip(u_opt, -self.max_steer, self.max_steer)
        except Exception:
            return self._fallback(lateral_error, heading_error, speed)

    def _fallback(self, e_y: float, e_psi: float, v: float) -> float:
        """Simple proportional fallback when CasADi is unavailable."""
        k1, k2 = 0.5, 1.0
        steer = k1 * e_y + k2 * e_psi
        return np.clip(steer, -self.max_steer, self.max_steer)
