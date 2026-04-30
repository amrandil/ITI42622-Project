"""CartPole with Variengien cosine reward (Gymnasium).

Derived from SelfOrgControl/CustomCartPoleEnv.py. Rendering removed.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CartPoleEnvContiReward1D(gym.Env):
    """
    Reward: cos(x*pi/(2L))² each step; termination uses standard CartPole limits.

    Same dynamics as Variengien's env (theta threshold 12°, x_threshold 2.4).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        cyclic_boundary: bool = False,
        auto_reset: bool = True,
        show_arrows: bool = True,  # noqa: ARG002 — kept for API compatibility
    ):
        self.cyclic_boundary = cyclic_boundary
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.kinematics_integrator = "euler"
        self.auto_reset = auto_reset

        self.theta_threshold_radians = 12 * 2 * math.pi / 360
        self.x_threshold = 2.4
        self._max_episode_steps = 10000

        high = np.array(
            [
                self.x_threshold * 2,
                np.finfo(np.float32).max,
                self.theta_threshold_radians * 2,
                np.finfo(np.float32).max,
            ],
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self._rng = np.random.default_rng()
        self.state = None
        self.steps_beyond_done = None
        self.step_nb = 0
        self.reset()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.step_nb = 0
        self.state = self._rng.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
        self.steps_beyond_done = None
        return np.array(self.state, dtype=np.float32), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.step_nb += 1
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if int(action) == 1 else -self.force_mag
        costheta = math.cos(theta)
        sintheta = math.sin(theta)
        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        thetaacc = (
            self.gravity * sintheta - costheta * temp
        ) / (
            self.length
            * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        if self.kinematics_integrator == "euler":
            x = x + self.tau * x_dot
            x_dot = x_dot + self.tau * xacc
            theta = theta + self.tau * theta_dot
            theta_dot = theta_dot + self.tau * thetaacc
        else:
            x_dot = x_dot + self.tau * xacc
            x = x + self.tau * x_dot
            theta_dot = theta_dot + self.tau * thetaacc
            theta = theta + self.tau * theta_dot

        if self.cyclic_boundary:
            if x > self.x_threshold:
                x = -self.x_threshold + 0.1
            if x < -self.x_threshold:
                x = self.x_threshold - 0.1

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)

        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
            or self.step_nb > self._max_episode_steps
        )
        truncated = False

        if terminated and self.auto_reset:
            self.state = self._rng.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
            self.step_nb = 0
            self.steps_beyond_done = None
            terminated = False

        reward = float(np.cos((x / self.x_threshold) * (np.pi / 2)) ** 2)
        if self.steps_beyond_done is None and terminated:
            self.steps_beyond_done = 0
        elif self.steps_beyond_done is not None:
            self.steps_beyond_done += 1

        return np.array(self.state, dtype=np.float32), reward, terminated, truncated, {}

    def set_state(self, new_state, pole_len=None):
        self.state = np.array(new_state, dtype=np.float32).reshape(4,)
        if pole_len is not None:
            self.length = pole_len
            self.polemass_length = self.masspole * self.length
