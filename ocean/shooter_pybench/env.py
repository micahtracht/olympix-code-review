from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PI = np.float32(3.14159265358979323846)
TWO_PI = np.float32(2.0) * PI
MAX_OBSTACLES = 4
OBS_BASE_SIZE = 14
OBS_PER_OBSTACLE = 5
OBSERVATION_SIZE = OBS_BASE_SIZE + MAX_OBSTACLES * OBS_PER_OBSTACLE
NUM_TURN_ACTIONS = 5
NUM_SHOOT_ACTIONS = 2
NUM_MOVE_ACTIONS = 5
AGENT_RADIUS = np.float32(0.02)
MAX_RESET_ATTEMPTS = 64

TARGET_BOUNCE = 0
TARGET_RANDOM = 1
TARGET_FLEE = 2
TARGET_STATIONARY = 3

HARD_LEFT = 0
SOFT_LEFT = 1
NOOP = 2
SOFT_RIGHT = 3
HARD_RIGHT = 4

HOLD_FIRE = 0
SHOOT = 1

MOVE_NOOP = 0
MOVE_UP = 1
MOVE_DOWN = 2
MOVE_LEFT = 3
MOVE_RIGHT = 4

OBS_AGENT_X = 0
OBS_AGENT_Y = 1
OBS_TARGET_VISIBLE = 2
OBS_TARGET_DX = 3
OBS_TARGET_DY = 4
OBS_TARGET_DISTANCE = 5
OBS_HEADING_SIN = 6
OBS_HEADING_COS = 7
OBS_AIM_ERROR_SIN = 8
OBS_AIM_ERROR_COS = 9
OBS_ABS_AIM_ERROR = 10
OBS_TARGET_VX = 11
OBS_TARGET_VY = 12
OBS_SHOT_COOLDOWN = 13

OBS_OBSTACLE_X = 0
OBS_OBSTACLE_Y = 1
OBS_OBSTACLE_W = 2
OBS_OBSTACLE_H = 3
OBS_OBSTACLE_ACTIVE = 4

TARGET_MODES = {
    "bounce": TARGET_BOUNCE,
    "random": TARGET_RANDOM,
    "flee": TARGET_FLEE,
    "stationary": TARGET_STATIONARY,
}
TURN_ACTIONS = {
    "hard_left": HARD_LEFT,
    "soft_left": SOFT_LEFT,
    "noop": NOOP,
    "soft_right": SOFT_RIGHT,
    "hard_right": HARD_RIGHT,
}
SHOOT_ACTIONS = {
    "hold_fire": HOLD_FIRE,
    "shoot": SHOOT,
}
MOVE_ACTIONS = {
    "noop": MOVE_NOOP,
    "up": MOVE_UP,
    "down": MOVE_DOWN,
    "left": MOVE_LEFT,
    "right": MOVE_RIGHT,
}
OBSERVATION_INDICES = {
    "agent_x": OBS_AGENT_X,
    "agent_y": OBS_AGENT_Y,
    "target_visible": OBS_TARGET_VISIBLE,
    "target_dx": OBS_TARGET_DX,
    "target_dy": OBS_TARGET_DY,
    "target_distance": OBS_TARGET_DISTANCE,
    "heading_sin": OBS_HEADING_SIN,
    "heading_cos": OBS_HEADING_COS,
    "aim_error_sin": OBS_AIM_ERROR_SIN,
    "aim_error_cos": OBS_AIM_ERROR_COS,
    "abs_aim_error": OBS_ABS_AIM_ERROR,
    "target_vx": OBS_TARGET_VX,
    "target_vy": OBS_TARGET_VY,
    "shot_cooldown": OBS_SHOT_COOLDOWN,
}
OBSTACLE_OBSERVATION_OFFSETS = {
    "x": OBS_OBSTACLE_X,
    "y": OBS_OBSTACLE_Y,
    "w": OBS_OBSTACLE_W,
    "h": OBS_OBSTACLE_H,
    "active": OBS_OBSTACLE_ACTIVE,
}


@dataclass(slots=True)
class ShooterConfig:
    max_steps: int = 10_000
    width: int = 1024
    height: int = 1024
    shot_cooldown: int = 10
    num_obstacles: int = 2
    target_mode: int = TARGET_BOUNCE
    target_vel: float = 0.002
    target_radius: float = 0.02
    obstacle_min_width: float = 0.06
    obstacle_max_width: float = 0.32
    obstacle_min_height: float = 0.06
    obstacle_max_height: float = 0.32
    move_speed: float = 0.01
    soft_turn_rate: float = 0.01
    hard_turn_rate: float = 0.04
    shot_cost: float = 0.002
    cooldown_penalty: float = 0.01
    aim_reward_scale: float = 0.01


def _as_float32(value: float) -> np.float32:
    return np.float32(value)


class VectorShooter:
    """Batched pure-Python/NumPy port of the C shooter environment.

    The public API follows the common vector env shape:
    `reset() -> observations` and
    `step(actions) -> observations, rewards, terminals, truncations, infos`.
    Actions are an `(num_envs, 3)` int array for turn, shoot, and move.
    """

    obs_size = OBSERVATION_SIZE
    action_sizes = (NUM_TURN_ACTIONS, NUM_SHOOT_ACTIONS, NUM_MOVE_ACTIONS)
    num_agents = 1

    def __init__(
        self,
        num_envs: int = 4096,
        seed: int = 73,
        config: ShooterConfig | None = None,
        **kwargs,
    ) -> None:
        if config is not None and kwargs:
            raise TypeError("pass either config or keyword overrides, not both")
        self.config = config if config is not None else ShooterConfig(**kwargs)
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.num_obstacles = int(np.clip(self.config.num_obstacles, 0, MAX_OBSTACLES))
        self.rng = (np.uint32(seed) + np.arange(self.num_envs, dtype=np.uint32)).astype(
            np.uint32
        )

        n = self.num_envs
        self.observations = np.zeros((n, OBSERVATION_SIZE), dtype=np.float32)
        self.rewards = np.zeros(n, dtype=np.float32)
        self.terminals = np.zeros(n, dtype=np.float32)
        self.truncations = np.zeros(n, dtype=np.float32)

        self.tick = np.zeros(n, dtype=np.int32)
        self.agent_x = np.zeros(n, dtype=np.float32)
        self.agent_y = np.zeros(n, dtype=np.float32)
        self.agent_heading = np.zeros(n, dtype=np.float32)
        self.agent_heading_vel = np.zeros(n, dtype=np.float32)
        self.ticks_since_reward = np.zeros(n, dtype=np.int32)
        self.hits_since_reset = np.zeros(n, dtype=np.int32)
        self.ticks_since_shot = np.zeros(n, dtype=np.int32)
        self.previous_abs_error = np.zeros(n, dtype=np.float32)
        self.episode_return = np.zeros(n, dtype=np.float32)

        self.target_x = np.zeros(n, dtype=np.float32)
        self.target_y = np.zeros(n, dtype=np.float32)
        self.target_vx = np.zeros(n, dtype=np.float32)
        self.target_vy = np.zeros(n, dtype=np.float32)
        self.target_r = np.full(n, self.config.target_radius, dtype=np.float32)
        self.target_walk_timer = np.zeros(n, dtype=np.int32)

        self.obstacle_x = np.zeros((n, MAX_OBSTACLES), dtype=np.float32)
        self.obstacle_y = np.zeros((n, MAX_OBSTACLES), dtype=np.float32)
        self.obstacle_w = np.zeros((n, MAX_OBSTACLES), dtype=np.float32)
        self.obstacle_h = np.zeros((n, MAX_OBSTACLES), dtype=np.float32)

        self.log_perf = np.float64(0.0)
        self.log_score = np.float64(0.0)
        self.log_episode_return = np.float64(0.0)
        self.log_episode_length = np.float64(0.0)
        self.log_n = np.float64(0.0)

        self.reset()

    def reset(self, seed: int | None = None, mask: np.ndarray | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = (
                np.uint32(seed) + np.arange(self.num_envs, dtype=np.uint32)
            ).astype(np.uint32)

        idx = self._mask_to_indices(mask)
        self.observations[idx] = 0.0
        for env_id in idx:
            self._reset_layout_one(int(env_id), clear_terminal=True)
        self._reset_aim_error(idx)
        self._compute_observations()
        return self.observations

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs, 3):
            raise ValueError(f"actions must have shape {(self.num_envs, 3)}")

        turn_action = actions[:, 0].astype(np.int32, copy=False)
        shoot_action = actions[:, 1].astype(np.int32, copy=False)
        move_action = actions[:, 2].astype(np.int32, copy=False)

        self.rewards[:] = 0.0
        self.terminals[:] = 0.0
        self.truncations[:] = 0.0
        self.tick += 1
        self.ticks_since_reward += 1
        self.ticks_since_shot += 1

        self._move_agents(move_action)
        self._turn_agents(turn_action)

        abs_error = np.abs(self._aim_error())
        visible = self._line_of_sight()
        self.rewards[visible] += _as_float32(self.config.aim_reward_scale) * (
            self.previous_abs_error[visible] - abs_error[visible]
        )
        self.previous_abs_error[:] = abs_error

        self._shoot(shoot_action, visible)
        self.episode_return += self.rewards

        done = self.tick >= int(self.config.max_steps)
        if np.any(done):
            self.terminals[done] = 1.0
            self._add_log(done)
            for env_id in np.flatnonzero(done):
                self._reset_layout_one(int(env_id), clear_terminal=False)

        live = ~done
        if np.any(live):
            self._update_target(live)

        self._reset_aim_error()
        self._compute_observations()
        return (
            self.observations,
            self.rewards,
            self.terminals,
            self.truncations,
            self._infos(),
        )

    def log(self) -> dict[str, float]:
        return {
            "perf": float(self.log_perf),
            "score": float(self.log_score),
            "episode_return": float(self.log_episode_return),
            "episode_length": float(self.log_episode_length),
            "n": float(self.log_n),
        }

    def close(self) -> None:
        pass

    def _infos(self) -> dict[str, float]:
        return self.log()

    def _mask_to_indices(self, mask: np.ndarray | None) -> np.ndarray:
        if mask is None:
            return np.arange(self.num_envs, dtype=np.int64)
        mask = np.asarray(mask)
        if mask.dtype == np.bool_:
            if mask.shape != (self.num_envs,):
                raise ValueError(f"mask must have shape {(self.num_envs,)}")
            return np.flatnonzero(mask)
        return mask.astype(np.int64, copy=False)

    def _randf_one(self, env_id: int) -> np.float32:
        self.rng[env_id] = np.uint32(
            (1664525 * int(self.rng[env_id]) + 1013904223) & 0xFFFFFFFF
        )
        return np.float32(int(self.rng[env_id] >> np.uint32(8)) * (1.0 / 16777216.0))

    def _randf(self, mask: np.ndarray | None = None) -> np.ndarray:
        idx = self._mask_to_indices(mask)
        self.rng[idx] = np.uint32(1664525) * self.rng[idx] + np.uint32(1013904223)
        return ((self.rng[idx] >> np.uint32(8)).astype(np.float32)) * np.float32(
            1.0 / 16777216.0
        )

    def _reset_layout_one(self, env_id: int, clear_terminal: bool) -> None:
        for _ in range(MAX_RESET_ATTEMPTS):
            if (
                self._reset_obstacles_one(env_id)
                and self._reset_agent_one(env_id, clear_terminal)
                and self._reset_target_one(env_id)
            ):
                return
        self._reset_fallback_layout_one(env_id, clear_terminal)

    def _reset_obstacles_one(self, env_id: int) -> bool:
        self.obstacle_x[env_id] = 0.0
        self.obstacle_y[env_id] = 0.0
        self.obstacle_w[env_id] = 0.0
        self.obstacle_h[env_id] = 0.0

        min_w = min(self.config.obstacle_min_width, self.config.obstacle_max_width)
        max_w = max(self.config.obstacle_min_width, self.config.obstacle_max_width)
        min_h = min(self.config.obstacle_min_height, self.config.obstacle_max_height)
        max_h = max(self.config.obstacle_min_height, self.config.obstacle_max_height)

        for i in range(self.num_obstacles):
            placed = False
            for _ in range(MAX_RESET_ATTEMPTS):
                w = min_w + self._randf_one(env_id) * (max_w - min_w)
                h = min_h + self._randf_one(env_id) * (max_h - min_h)
                w = np.float32(np.clip(w, 0.02, 0.95))
                h = np.float32(np.clip(h, 0.02, 0.75))
                x = self._randf_one(env_id) * (1.0 - w)
                y = np.float32(0.1) + self._randf_one(env_id) * (0.8 - h)

                separated = True
                for j in range(i):
                    separated = bool(
                        x + w < self.obstacle_x[env_id, j]
                        or self.obstacle_x[env_id, j] + self.obstacle_w[env_id, j] < x
                        or y + h < self.obstacle_y[env_id, j]
                        or self.obstacle_y[env_id, j] + self.obstacle_h[env_id, j] < y
                    )
                    if not separated:
                        break
                if separated:
                    self.obstacle_x[env_id, i] = x
                    self.obstacle_y[env_id, i] = y
                    self.obstacle_w[env_id, i] = w
                    self.obstacle_h[env_id, i] = h
                    placed = True
                    break
            if not placed:
                return False
        return True

    def _reset_agent_one(self, env_id: int, clear_terminal: bool) -> bool:
        placed = False
        x = y = np.float32(0.0)
        for _ in range(MAX_RESET_ATTEMPTS):
            x = self._randf_one(env_id)
            y = self._randf_one(env_id)
            if not self._agent_in_obstacle_one(env_id, x, y):
                placed = True
                break
        if not placed:
            return False

        self.agent_x[env_id] = x
        self.agent_y[env_id] = y
        self.agent_heading[env_id] = self._randf_one(env_id) * TWO_PI
        self.agent_heading_vel[env_id] = 0.0
        self.ticks_since_reward[env_id] = 0
        self.hits_since_reset[env_id] = 0
        self.ticks_since_shot[env_id] = int(self.config.shot_cooldown)
        self.episode_return[env_id] = 0.0
        self.tick[env_id] = 0
        self.rewards[env_id] = 0.0
        if clear_terminal:
            self.terminals[env_id] = 0.0
        return True

    def _reset_target_one(self, env_id: int) -> bool:
        placed = False
        x = y = np.float32(0.0)
        for _ in range(MAX_RESET_ATTEMPTS):
            x = self._randf_one(env_id)
            y = self._randf_one(env_id)
            if 0.1 <= y <= 0.9 and not self._target_in_obstacle_one(env_id, x, y):
                placed = True
                break
        if not placed:
            return False

        self.target_x[env_id] = x
        self.target_y[env_id] = y
        self.target_vx[env_id] = 0.0
        self.target_vy[env_id] = (
            self.config.target_vel if self.config.target_mode == TARGET_BOUNCE else 0.0
        )
        self.target_r[env_id] = self.config.target_radius
        self.target_walk_timer[env_id] = 0
        return True

    def _reset_fallback_layout_one(self, env_id: int, clear_terminal: bool) -> None:
        fallback = (
            (0.42, 0.28, 0.08, 0.12),
            (0.42, 0.60, 0.08, 0.12),
            (0.62, 0.28, 0.08, 0.12),
            (0.62, 0.60, 0.08, 0.12),
        )
        self.obstacle_x[env_id] = 0.0
        self.obstacle_y[env_id] = 0.0
        self.obstacle_w[env_id] = 0.0
        self.obstacle_h[env_id] = 0.0
        for i in range(self.num_obstacles):
            x, y, w, h = fallback[i]
            self.obstacle_x[env_id, i] = x
            self.obstacle_y[env_id, i] = y
            self.obstacle_w[env_id, i] = w
            self.obstacle_h[env_id, i] = h

        self.agent_x[env_id] = 0.25
        self.agent_y[env_id] = 0.5
        self.agent_heading[env_id] = 0.0
        self.agent_heading_vel[env_id] = 0.0
        self.ticks_since_reward[env_id] = 0
        self.hits_since_reset[env_id] = 0
        self.ticks_since_shot[env_id] = int(self.config.shot_cooldown)
        self.episode_return[env_id] = 0.0

        self.target_x[env_id] = 0.75
        self.target_y[env_id] = 0.5
        self.target_vx[env_id] = 0.0
        self.target_vy[env_id] = (
            self.config.target_vel if self.config.target_mode == TARGET_BOUNCE else 0.0
        )
        self.target_r[env_id] = self.config.target_radius
        self.target_walk_timer[env_id] = 0

        self.tick[env_id] = 0
        self.rewards[env_id] = 0.0
        if clear_terminal:
            self.terminals[env_id] = 0.0

    def _point_in_obstacle_one(
        self, env_id: int, obstacle_idx: int, x: float, y: float, radius: float
    ) -> bool:
        return bool(
            x >= self.obstacle_x[env_id, obstacle_idx] - radius
            and x <= self.obstacle_x[env_id, obstacle_idx] + self.obstacle_w[env_id, obstacle_idx] + radius
            and y >= self.obstacle_y[env_id, obstacle_idx] - radius
            and y <= self.obstacle_y[env_id, obstacle_idx] + self.obstacle_h[env_id, obstacle_idx] + radius
        )

    def _agent_in_obstacle_one(self, env_id: int, x: float, y: float) -> bool:
        for i in range(self.num_obstacles):
            if self._point_in_obstacle_one(env_id, i, x, y, float(AGENT_RADIUS)):
                return True
        return False

    def _target_in_obstacle_one(self, env_id: int, x: float, y: float) -> bool:
        for i in range(self.num_obstacles):
            if self._point_in_obstacle_one(env_id, i, x, y, self.config.target_radius):
                return True
        return False

    def _agent_in_obstacle(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        hit = np.zeros(self.num_envs, dtype=bool)
        for i in range(self.num_obstacles):
            hit |= (
                (x >= self.obstacle_x[:, i] - AGENT_RADIUS)
                & (x <= self.obstacle_x[:, i] + self.obstacle_w[:, i] + AGENT_RADIUS)
                & (y >= self.obstacle_y[:, i] - AGENT_RADIUS)
                & (y <= self.obstacle_y[:, i] + self.obstacle_h[:, i] + AGENT_RADIUS)
            )
        return hit

    def _target_in_obstacle(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        hit = np.zeros(self.num_envs, dtype=bool)
        radius = _as_float32(self.config.target_radius)
        for i in range(self.num_obstacles):
            hit |= (
                (x >= self.obstacle_x[:, i] - radius)
                & (x <= self.obstacle_x[:, i] + self.obstacle_w[:, i] + radius)
                & (y >= self.obstacle_y[:, i] - radius)
                & (y <= self.obstacle_y[:, i] + self.obstacle_h[:, i] + radius)
            )
        return hit

    def _aim_error(self) -> np.ndarray:
        desired = np.arctan2(
            self.target_y - self.agent_y,
            self.target_x - self.agent_x,
        ).astype(np.float32)
        return self._angle_diff(self.agent_heading, desired)
    
    def _angle_diff(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        def scalar_angle_diff(x: float, y: float) -> np.float32:
            return np.float32((x - y + float(PI)) % float(TWO_PI) - float(PI))

        return np.vectorize(scalar_angle_diff, otypes=[np.float32])(a, b)


    def _move_agents(self, move_action: np.ndarray) -> None:
        next_x = self.agent_x.copy()
        next_y = self.agent_y.copy()
        speed = _as_float32(self.config.move_speed)
        next_y[move_action == MOVE_UP] -= speed
        next_y[move_action == MOVE_DOWN] += speed
        next_x[move_action == MOVE_LEFT] -= speed
        next_x[move_action == MOVE_RIGHT] += speed
        np.clip(next_x, 0.0, 1.0, out=next_x)
        np.clip(next_y, 0.0, 1.0, out=next_y)

        valid = ~self._agent_in_obstacle(next_x, next_y)
        self.agent_x[valid] = next_x[valid]
        self.agent_y[valid] = next_y[valid]

    def _turn_agents(self, turn_action: np.ndarray) -> None:
        self.agent_heading_vel[:] = 0.0
        self.agent_heading_vel[turn_action == HARD_LEFT] = self.config.hard_turn_rate
        self.agent_heading_vel[turn_action == SOFT_LEFT] = self.config.soft_turn_rate
        self.agent_heading_vel[turn_action == SOFT_RIGHT] = -self.config.soft_turn_rate
        self.agent_heading_vel[turn_action == HARD_RIGHT] = -self.config.hard_turn_rate
        self.agent_heading[:] = np.mod(
            self.agent_heading + self.agent_heading_vel, TWO_PI
        ).astype(np.float32)

    def _shoot(self, shoot_action: np.ndarray, visible: np.ndarray) -> None:
        shoot = shoot_action == SHOOT
        cooled = self.ticks_since_shot >= int(self.config.shot_cooldown)
        good_shot = shoot & cooled
        if np.any(good_shot):
            self.rewards[good_shot] -= self.config.shot_cost
            self.ticks_since_shot[good_shot] = 0

            direction_x = np.cos(self.agent_heading).astype(np.float32)
            direction_y = np.sin(self.agent_heading).astype(np.float32)
            vx = self.target_x - self.agent_x
            vy = self.target_y - self.agent_y
            along_ray = direction_x * vx + direction_y * vy
            mag_v = vx * vx + vy * vy
            r_sq = _as_float32(self.config.target_radius) ** np.float32(2.0)
            hit = (
                good_shot
                & visible
                & (along_ray > 0.0)
                & ((mag_v - along_ray * along_ray) < r_sq)
            )
            if np.any(hit):
                self.rewards[hit] += 1.0
                self.hits_since_reset[hit] += 1
                self.ticks_since_reward[hit] = 0
                for env_id in np.flatnonzero(hit):
                    i = int(env_id)
                    if self._reset_target_one(i):
                        continue
                    step_reward = np.float32(self.rewards[i])
                    episode_return = np.float32(self.episode_return[i])
                    tick = np.int32(self.tick[i])
                    hits = np.int32(self.hits_since_reset[i])
                    self._reset_layout_one(i, clear_terminal=False)
                    self.rewards[i] = step_reward
                    self.episode_return[i] = episode_return
                    self.hits_since_reset[i] = hits
                    self.tick[i] = tick

        cooldown_miss = shoot & ~cooled
        self.rewards[cooldown_miss] -= self.config.cooldown_penalty

    def _line_of_sight(self) -> np.ndarray:
        visible = np.ones(self.num_envs, dtype=bool)
        for i in range(self.num_obstacles):
            visible &= ~self._segment_intersects_obstacle(i)
        return visible


    def _segment_intersects_obstacle(self, obstacle_idx: int) -> np.ndarray:
        x0 = np.ascontiguousarray(self.agent_x)
        y0 = np.ascontiguousarray(self.agent_y)
        x1 = np.ascontiguousarray(self.target_x)
        y1 = np.ascontiguousarray(self.target_y)

        dx = np.ascontiguousarray(x1 - x0)
        dy = np.ascontiguousarray(y1 - y0)

        min_x = self.obstacle_x[:, obstacle_idx].astype(np.float64)
        max_x = min_x + self.obstacle_w[:, obstacle_idx].astype(np.float64)
        min_y = self.obstacle_y[:, obstacle_idx].astype(np.float64)
        max_y = min_y + self.obstacle_h[:, obstacle_idx].astype(np.float64)

        tmin = np.zeros(self.num_envs, dtype=np.float32)
        tmax = np.ones(self.num_envs, dtype=np.float32)
        valid = np.ones(self.num_envs, dtype=bool)

        parallel_x = np.abs(dx) < np.float32(1e-8)
        valid &= ~(parallel_x & ((x0 < min_x) | (x0 > max_x)))
        nonparallel_x = ~parallel_x
        inv = np.empty_like(dx)
        inv[nonparallel_x] = 1.0 / dx[nonparallel_x]
        t1 = np.empty_like(dx)
        t2 = np.empty_like(dx)
        t1[nonparallel_x] = (min_x[nonparallel_x] - x0[nonparallel_x]) * inv[
            nonparallel_x
        ]
        t2[nonparallel_x] = (max_x[nonparallel_x] - x0[nonparallel_x]) * inv[
            nonparallel_x
        ]
        lo = np.minimum(t1[nonparallel_x], t2[nonparallel_x])
        hi = np.maximum(t1[nonparallel_x], t2[nonparallel_x])
        tmin[nonparallel_x] = np.maximum(tmin[nonparallel_x], lo)
        tmax[nonparallel_x] = np.minimum(tmax[nonparallel_x], hi)
        valid &= tmin <= tmax

        parallel_y = np.abs(dy) < np.float32(1e-8)
        valid &= ~(parallel_y & ((y0 < min_y) | (y0 > max_y)))
        nonparallel_y = ~parallel_y
        inv[nonparallel_y] = 1.0 / dy[nonparallel_y]
        t1[nonparallel_y] = (min_y[nonparallel_y] - y0[nonparallel_y]) * inv[
            nonparallel_y
        ]
        t2[nonparallel_y] = (max_y[nonparallel_y] - y0[nonparallel_y]) * inv[
            nonparallel_y
        ]
        lo = np.minimum(t1[nonparallel_y], t2[nonparallel_y])
        hi = np.maximum(t1[nonparallel_y], t2[nonparallel_y])
        tmin[nonparallel_y] = np.maximum(tmin[nonparallel_y], lo)
        tmax[nonparallel_y] = np.minimum(tmax[nonparallel_y], hi)
        valid &= tmin <= tmax
        return valid & (tmax >= 0.0) & (tmin <= 1.0)

    def _sin_cos(self, angle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Compute sin/cos together so callers don't make two separate passes.
        def scalar_sin_cos(x: float) -> tuple[np.float32, np.float32]:
            return np.float32(np.sin(x)), np.float32(np.cos(x))

        return np.vectorize(
            scalar_sin_cos,
            otypes=[np.float32, np.float32],
        )(angle)

    def _compute_observations(self) -> None:
        dx = (self.target_x - self.agent_x).astype(np.float32)
        dy = (self.target_y - self.agent_y).astype(np.float32)
        distance = np.sqrt(dx * dx + dy * dy).astype(np.float32)
        error = self._aim_error()
        abs_error = np.abs(error).astype(np.float32)
        visible = self._line_of_sight()
        if self.config.shot_cooldown <= 0:
            cooldown = np.ones(self.num_envs, dtype=np.float32)
        else:
            cooldown = np.clip(
                self.ticks_since_shot.astype(np.float32)
                / np.float32(self.config.shot_cooldown),
                0.0,
                1.0,
            ).astype(np.float32)

        hidden = ~visible
        dx[hidden] = 0.0
        dy[hidden] = 0.0
        distance[hidden] = 0.0
        error[hidden] = 0.0
        abs_error[hidden] = 0.0

        obs = self.observations
        obs[:, OBS_AGENT_X] = self.agent_x
        obs[:, OBS_AGENT_Y] = self.agent_y
        obs[:, OBS_TARGET_VISIBLE] = visible.astype(np.float32)
        obs[:, OBS_TARGET_DX] = dx
        obs[:, OBS_TARGET_DY] = dy
        obs[:, OBS_TARGET_DISTANCE] = distance
        heading_sin, heading_cos = self._sin_cos(self.agent_heading)
        error_sin, error_cos = self._sin_cos(error)
        obs[:, OBS_HEADING_SIN] = heading_sin
        obs[:, OBS_HEADING_COS] = heading_cos
        obs[:, OBS_AIM_ERROR_SIN] = error_sin
        obs[:, OBS_AIM_ERROR_COS] = error_cos
        obs[:, OBS_ABS_AIM_ERROR] = abs_error / PI
        obs[:, OBS_TARGET_VX] = np.where(visible, self.target_vx, 0.0)
        obs[:, OBS_TARGET_VY] = np.where(visible, self.target_vy, 0.0)
        obs[:, OBS_SHOT_COOLDOWN] = cooldown

        for i in range(MAX_OBSTACLES):
            idx = OBS_BASE_SIZE + i * OBS_PER_OBSTACLE
            active = i < self.num_obstacles
            if active:
                obs[:, idx + OBS_OBSTACLE_X] = self.obstacle_x[:, i]
                obs[:, idx + OBS_OBSTACLE_Y] = self.obstacle_y[:, i]
                obs[:, idx + OBS_OBSTACLE_W] = self.obstacle_w[:, i]
                obs[:, idx + OBS_OBSTACLE_H] = self.obstacle_h[:, i]
                obs[:, idx + OBS_OBSTACLE_ACTIVE] = 1.0
            else:
                obs[:, idx : idx + OBS_PER_OBSTACLE] = 0.0

    def _reset_aim_error(self, idx: np.ndarray | None = None) -> None:
        error = np.abs(self._aim_error()).astype(np.float32)
        if idx is None:
            self.previous_abs_error[:] = error
        else:
            self.previous_abs_error[idx] = error[idx]

    def _add_log(self, done: np.ndarray) -> None:
        hits = self.hits_since_reset[done].astype(np.float64)
        self.log_perf += np.sum(hits / float(self.config.max_steps))
        self.log_score += np.sum(hits)
        self.log_episode_return += np.sum(self.episode_return[done].astype(np.float64))
        self.log_episode_length += np.sum(self.tick[done].astype(np.float64))
        self.log_n += np.sum(done)

    def _pick_random_walk_velocity(self, mask: np.ndarray) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        angle = self._randf(idx) * TWO_PI
        self.target_vx[idx] = np.cos(angle) * self.config.target_vel
        self.target_vy[idx] = np.sin(angle) * self.config.target_vel
        self.target_walk_timer[idx] = 30 + (self._randf(idx) * 90.0).astype(np.int32)

    def _pick_flee_velocity(self, mask: np.ndarray) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        dx = self.target_x[idx] - self.agent_x[idx]
        dy = self.target_y[idx] - self.agent_y[idx]
        dist = np.sqrt(dx * dx + dy * dy).astype(np.float32)
        too_close = dist < np.float32(1e-5)
        if np.any(too_close):
            angle = self._randf(idx[too_close]) * TWO_PI
            dx[too_close] = np.cos(angle)
            dy[too_close] = np.sin(angle)
            dist[too_close] = 1.0
        self.target_vx[idx] = self.config.target_vel * dx / dist
        self.target_vy[idx] = self.config.target_vel * dy / dist

    def _target_try_move(
        self, mask: np.ndarray, vx: np.ndarray, vy: np.ndarray
    ) -> np.ndarray:
        idx = np.flatnonzero(mask)
        moved = np.zeros(self.num_envs, dtype=bool)
        if idx.size == 0:
            return moved
        next_x = np.clip(
            self.target_x[idx] + vx[idx],
            self.config.target_radius,
            1.0 - self.config.target_radius,
        ).astype(np.float32)
        next_y = np.clip(self.target_y[idx] + vy[idx], 0.1, 0.9).astype(np.float32)
        obstacle_hit_all = self._target_in_obstacle_for_indices(idx, next_x, next_y)
        ok_idx = idx[~obstacle_hit_all]
        self.target_x[ok_idx] = next_x[~obstacle_hit_all]
        self.target_y[ok_idx] = next_y[~obstacle_hit_all]
        moved[ok_idx] = True
        return moved

    def _target_in_obstacle_for_indices(
        self, idx: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        hit = np.zeros(idx.size, dtype=bool)
        radius = _as_float32(self.config.target_radius)
        for i in range(self.num_obstacles):
            hit |= (
                (x >= self.obstacle_x[idx, i] - radius)
                & (x <= self.obstacle_x[idx, i] + self.obstacle_w[idx, i] + radius)
                & (y >= self.obstacle_y[idx, i] - radius)
                & (y <= self.obstacle_y[idx, i] + self.obstacle_h[idx, i] + radius)
            )
        return hit

    def _update_target(self, live: np.ndarray) -> None:
        mode = int(self.config.target_mode)
        if mode == TARGET_STATIONARY or self.config.target_vel == 0.0:
            self.target_vx[live] = 0.0
            self.target_vy[live] = 0.0
            return

        if mode == TARGET_RANDOM:
            self.target_walk_timer[live] -= 1
            needs_velocity = live & (self.target_walk_timer <= 0)
            self._pick_random_walk_velocity(needs_velocity)
            moved = self._target_try_move(live, self.target_vx, self.target_vy)
            blocked = live & ~moved
            self._pick_random_walk_velocity(blocked)
            self._target_try_move(blocked, self.target_vx, self.target_vy)
            return

        if mode == TARGET_FLEE:
            self._pick_flee_velocity(live)
            moved = self._target_try_move(live, self.target_vx, self.target_vy)
            blocked = live & ~moved
            old_vx = self.target_vx[blocked].copy()
            self.target_vx[blocked] = self.target_vy[blocked]
            self.target_vy[blocked] = -old_vx
            moved = self._target_try_move(blocked, self.target_vx, self.target_vy)
            blocked &= ~moved
            self.target_vx[blocked] = -self.target_vx[blocked]
            self.target_vy[blocked] = -self.target_vy[blocked]
            self._target_try_move(blocked, self.target_vx, self.target_vy)
            return

        zeros = np.zeros(self.num_envs, dtype=np.float32)
        moved = self._target_try_move(live, zeros, self.target_vy)
        blocked = live & ~moved
        self.target_vy[blocked] *= -1.0
        self._target_try_move(blocked, zeros, self.target_vy)
        self.target_vx[live] = 0.0
