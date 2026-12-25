"""PD controller that tracks incremental pose targets in the robot frame."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


class PIDController:
    """Closed-loop PD controller for tracking incremental targets in robot frame."""

    def __init__(
        self,
        Kp_trans: float = 3.0,
        Kd_trans: float = 0.5,
        Kp_yaw: float = 4.0,
        Kd_yaw: float = 0.5,
        max_v: float = 0.5,
        max_w: float = 1.2,
    ):
        self.Kp_trans = Kp_trans
        self.Kd_trans = Kd_trans
        self.Kp_yaw = Kp_yaw
        self.Kd_yaw = Kd_yaw
        self.max_v = max_v
        self.max_w = max_w

    def solve(
        self,
        odom: np.ndarray,
        target: np.ndarray,
        vel: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float, float]:
        if vel is None:
            vel = np.zeros(2)
        translation_error, yaw_error = self.calculate_errors(odom, target)
        v, w = self.pd_step(translation_error, yaw_error, vel[0], vel[1])
        return v, w, translation_error, yaw_error

    def pd_step(
        self,
        translation_error: float,
        yaw_error: float,
        linear_vel: float,
        angular_vel: float,
    ) -> Tuple[float, float]:
        translation_error = max(-1.0, min(1.0, translation_error))
        yaw_error = max(-1.0, min(1.0, yaw_error))

        linear_velocity = self.Kp_trans * translation_error - self.Kd_trans * linear_vel
        angular_velocity = self.Kp_yaw * yaw_error - self.Kd_yaw * angular_vel

        linear_velocity = max(-self.max_v, min(self.max_v, linear_velocity))
        angular_velocity = max(-self.max_w, min(self.max_w, angular_velocity))
        return linear_velocity, angular_velocity

    def calculate_errors(self, odom: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
        dx = target[0, 3] - odom[0, 3]
        dy = target[1, 3] - odom[1, 3]

        odom_yaw = math.atan2(odom[1, 0], odom[0, 0])
        target_yaw = math.atan2(target[1, 0], target[0, 0])

        translation_error = dx * np.cos(odom_yaw) + dy * np.sin(odom_yaw)
        yaw_error = target_yaw - odom_yaw
        yaw_error = (yaw_error + math.pi) % (2.0 * math.pi) - math.pi
        return translation_error, yaw_error
