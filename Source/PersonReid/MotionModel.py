import numpy as np

MEASUREMENT_MATRIX = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
INITIAL_SPEED_STD = 0.1  # metres per frame: walking pace is unknown until a second sighting


class FloorKalmanFilter:
    """Constant-velocity Kalman filter for one person's position on the floor plan.

    State is [x, y, vx, vy] in metres and metres per frame. Sightings of the same person from
    several cameras in one frame are fused by sequential updates.
    """

    def __init__(self, position: np.ndarray, frame_index: int, measurement_noise_m: float, acceleration_noise: float):
        self.state = np.array([position[0], position[1], 0.0, 0.0], dtype=np.float64)
        self.covariance = np.diag([measurement_noise_m**2] * 2 + [INITIAL_SPEED_STD**2] * 2)
        self.measurement_covariance = np.eye(2) * measurement_noise_m**2
        self.acceleration_noise = acceleration_noise
        self.last_update_frame = frame_index

    @property
    def position(self) -> np.ndarray:
        return self.state[:2]

    @property
    def velocity(self) -> np.ndarray:
        return self.state[2:]

    @property
    def position_covariance(self) -> np.ndarray:
        return self.covariance[:2, :2]

    def _predicted(self, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        elapsed = frame_index - self.last_update_frame
        if elapsed <= 0:
            return self.state, self.covariance
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = elapsed
        # Discrete white-noise acceleration: uncertainty grows with the cube/fourth power of the gap
        quarter, half, full = elapsed**4 / 4, elapsed**3 / 2, elapsed**2
        process_noise = self.acceleration_noise**2 * np.array([
            [quarter, 0, half, 0],
            [0, quarter, 0, half],
            [half, 0, full, 0],
            [0, half, 0, full],
        ])
        return transition @ self.state, transition @ self.covariance @ transition.T + process_noise

    def predict_position(self, frame_index: int) -> np.ndarray:
        return self._predicted(frame_index)[0][:2]

    def gate_distance_sq(self, position: np.ndarray, frame_index: int) -> float:
        """Squared Mahalanobis distance of a sighting from the predicted position (chi-square, 2 dof)."""
        state, covariance = self._predicted(frame_index)
        innovation = position - state[:2]
        innovation_covariance = covariance[:2, :2] + self.measurement_covariance
        return float(innovation @ np.linalg.solve(innovation_covariance, innovation))

    def update(self, position: np.ndarray, frame_index: int) -> None:
        state, covariance = self._predicted(frame_index)
        innovation = position - state[:2]
        innovation_covariance = covariance[:2, :2] + self.measurement_covariance
        gain = np.linalg.solve(innovation_covariance, covariance[:2, :]).T
        self.state = state + gain @ innovation
        # Joseph form keeps the covariance symmetric positive definite despite rounding
        correction = np.eye(4) - gain @ MEASUREMENT_MATRIX
        self.covariance = correction @ covariance @ correction.T + gain @ self.measurement_covariance @ gain.T
        self.last_update_frame = max(self.last_update_frame, frame_index)
