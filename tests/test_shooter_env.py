import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ocean.shooter import shooter


ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build" / "shooter_tests"
LIB_PATH = BUILD_DIR / "libshooter_tests.so"


RAYLIB_STUB = r"""
#pragma once
typedef struct Color { unsigned char r, g, b, a; } Color;
typedef struct Vector2 { float x, y; } Vector2;
#define KEY_ESCAPE 256
#define BLACK ((Color){0, 0, 0, 255})
#define RED ((Color){230, 41, 55, 255})
#define BLUE ((Color){0, 121, 241, 255})
#define YELLOW ((Color){253, 249, 0, 255})
static inline int IsWindowReady(void) { return 0; }
static inline void InitWindow(int width, int height, const char* title) {
    (void)width; (void)height; (void)title;
}
static inline void SetTargetFPS(int fps) { (void)fps; }
static inline int IsKeyDown(int key) { (void)key; return 0; }
static inline void BeginDrawing(void) {}
static inline void ClearBackground(Color color) { (void)color; }
static inline void DrawLineEx(Vector2 start, Vector2 end, float thick, Color color) {
    (void)start; (void)end; (void)thick; (void)color;
}
static inline void DrawCircle(int x, int y, float radius, Color color) {
    (void)x; (void)y; (void)radius; (void)color;
}
static inline void DrawRectangle(int x, int y, int width, int height, Color color) {
    (void)x; (void)y; (void)width; (void)height; (void)color;
}
static inline void EndDrawing(void) {}
static inline void CloseWindow(void) {}
"""


SHIM = r"""
#include <stdlib.h>
#include "ocean/shooter/shooter.h"

Shooter* shooter_test_make(unsigned int seed, int target_mode, int num_obstacles) {
    Shooter* env = (Shooter*)calloc(1, sizeof(Shooter));
    env->num_agents = 1;
    env->max_steps = 200;
    env->width = 1024;
    env->height = 1024;
    env->shot_cooldown = 10;
    env->num_obstacles = num_obstacles;
    env->target_mode = target_mode;
    env->target_vel = 0.002f;
    env->target_radius = 0.02f;
    env->obstacle_min_width = 0.06f;
    env->obstacle_max_width = 0.32f;
    env->obstacle_min_height = 0.06f;
    env->obstacle_max_height = 0.32f;
    env->move_speed = 0.01f;
    env->soft_turn_rate = 0.01f;
    env->hard_turn_rate = 0.04f;
    env->shot_cost = 0.002f;
    env->cooldown_penalty = 0.01f;
    env->aim_reward_scale = 0.01f;
    env->rng = seed;
    env->observations = (float*)calloc(SHOOTER_OBS_SIZE, sizeof(float));
    env->actions = (float*)calloc(3, sizeof(float));
    env->rewards = (float*)calloc(1, sizeof(float));
    env->terminals = (float*)calloc(1, sizeof(float));
    init(env);
    return env;
}

void shooter_test_free(Shooter* env) {
    free(env->observations);
    free(env->actions);
    free(env->rewards);
    free(env->terminals);
    free(env);
}

void shooter_test_reset(Shooter* env) { c_reset(env); }
void shooter_test_compute(Shooter* env) { compute_observations(env); }
int shooter_test_line_of_sight(Shooter* env) { return shooter_line_of_sight(env); }
float* shooter_test_observations(Shooter* env) { return env->observations; }
float shooter_test_reward(Shooter* env) { return env->rewards[0]; }
float shooter_test_terminal(Shooter* env) { return env->terminals[0]; }
int shooter_test_hits(Shooter* env) { return env->agent.hits_since_reset; }
int shooter_test_ticks_since_shot(Shooter* env) { return env->agent.ticks_since_shot; }

void shooter_test_set_agent(Shooter* env, float x, float y, float heading) {
    env->agent.x = x;
    env->agent.y = y;
    env->agent.heading = shooter_wrap_angle(heading);
    env->agent.heading_vel = 0.0f;
    env->agent.ticks_since_reward = 0;
    env->agent.hits_since_reset = 0;
    env->agent.ticks_since_shot = env->shot_cooldown;
    env->agent.previous_abs_error = 0.0f;
    env->agent.episode_return = 0.0f;
}

void shooter_test_set_target(Shooter* env, float x, float y, float vx, float vy) {
    env->target.x = x;
    env->target.y = y;
    env->target.vx = vx;
    env->target.vy = vy;
    env->target.r = env->target_radius;
    env->target.walk_timer = 0;
}

void shooter_test_set_obstacle(Shooter* env, int idx, float x, float y, float w, float h) {
    env->obstacles[idx].x = x;
    env->obstacles[idx].y = y;
    env->obstacles[idx].w = w;
    env->obstacles[idx].h = h;
}

void shooter_test_set_num_obstacles(Shooter* env, int num_obstacles) {
    env->num_obstacles = num_obstacles;
}

void shooter_test_set_ticks_since_shot(Shooter* env, int ticks) {
    env->agent.ticks_since_shot = ticks;
}

void shooter_test_set_previous_abs_error(Shooter* env, float error) {
    env->agent.previous_abs_error = error;
}

void shooter_test_step(Shooter* env, int turn, int shoot, int move) {
    env->actions[0] = (float)turn;
    env->actions[1] = (float)shoot;
    env->actions[2] = (float)move;
    c_step(env);
}
"""


def _build_lib():
    if shutil.which("gcc") is None:
        pytest.skip("gcc is required to compile the shooter C test shim")

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "raylib.h").write_text(RAYLIB_STUB)
    shim_path = BUILD_DIR / "shooter_tests.c"
    shim_path.write_text(SHIM)

    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            "-O2",
            "-ffunction-sections",
            "-Wl,--gc-sections",
            "-I",
            str(BUILD_DIR),
            "-I",
            str(ROOT),
            str(shim_path),
            "-lm",
            "-o",
            str(LIB_PATH),
        ],
        check=True,
        cwd=ROOT,
    )

    lib = ctypes.CDLL(str(LIB_PATH))
    lib.shooter_test_make.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int]
    lib.shooter_test_make.restype = ctypes.c_void_p
    lib.shooter_test_free.argtypes = [ctypes.c_void_p]
    lib.shooter_test_reset.argtypes = [ctypes.c_void_p]
    lib.shooter_test_compute.argtypes = [ctypes.c_void_p]
    lib.shooter_test_line_of_sight.argtypes = [ctypes.c_void_p]
    lib.shooter_test_line_of_sight.restype = ctypes.c_int
    lib.shooter_test_observations.argtypes = [ctypes.c_void_p]
    lib.shooter_test_observations.restype = ctypes.POINTER(ctypes.c_float)
    lib.shooter_test_reward.argtypes = [ctypes.c_void_p]
    lib.shooter_test_reward.restype = ctypes.c_float
    lib.shooter_test_terminal.argtypes = [ctypes.c_void_p]
    lib.shooter_test_terminal.restype = ctypes.c_float
    lib.shooter_test_hits.argtypes = [ctypes.c_void_p]
    lib.shooter_test_hits.restype = ctypes.c_int
    lib.shooter_test_ticks_since_shot.argtypes = [ctypes.c_void_p]
    lib.shooter_test_ticks_since_shot.restype = ctypes.c_int
    lib.shooter_test_set_agent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.shooter_test_set_target.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.shooter_test_set_obstacle.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.shooter_test_set_num_obstacles.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.shooter_test_set_ticks_since_shot.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.shooter_test_set_previous_abs_error.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.shooter_test_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    return lib


@pytest.fixture(scope="session")
def lib():
    return _build_lib()


@pytest.fixture
def env(lib):
    ptr = lib.shooter_test_make(
        123,
        shooter.TARGET_MODES["stationary"],
        0,
    )
    try:
        yield ptr
    finally:
        lib.shooter_test_free(ptr)


def obs_array(lib, env):
    ptr = lib.shooter_test_observations(env)
    return np.ctypeslib.as_array(ptr, shape=(shooter.OBSERVATION_SIZE,)).copy()


def set_clear_fixture(lib, env):
    lib.shooter_test_set_num_obstacles(env, 0)
    lib.shooter_test_set_agent(env, 0.25, 0.50, 0.0)
    lib.shooter_test_set_target(env, 0.75, 0.50, 0.01, -0.02)


def test_line_of_sight_is_clear_without_intersecting_obstacles(lib, env):
    set_clear_fixture(lib, env)
    lib.shooter_test_set_num_obstacles(env, 1)
    lib.shooter_test_set_obstacle(env, 0, 0.45, 0.70, 0.10, 0.10)

    assert lib.shooter_test_line_of_sight(env) == 1


def test_line_of_sight_is_blocked_by_obstacle_crossing_segment(lib, env):
    set_clear_fixture(lib, env)
    lib.shooter_test_set_num_obstacles(env, 1)
    lib.shooter_test_set_obstacle(env, 0, 0.45, 0.40, 0.10, 0.20)

    assert lib.shooter_test_line_of_sight(env) == 0


def test_observation_layout_for_visible_target(lib, env):
    set_clear_fixture(lib, env)
    lib.shooter_test_set_ticks_since_shot(env, 5)
    lib.shooter_test_compute(env)
    obs = obs_array(lib, env)
    idx = shooter.OBSERVATION_INDICES

    assert obs.shape == (34,)
    assert obs[idx["agent_x"]] == pytest.approx(0.25)
    assert obs[idx["agent_y"]] == pytest.approx(0.50)
    assert obs[idx["target_visible"]] == 1.0
    assert obs[idx["target_dx"]] == pytest.approx(0.50)
    assert obs[idx["target_dy"]] == pytest.approx(0.0)
    assert obs[idx["target_distance"]] == pytest.approx(0.50)
    assert obs[idx["heading_sin"]] == pytest.approx(0.0, abs=1e-6)
    assert obs[idx["heading_cos"]] == pytest.approx(1.0, abs=1e-6)
    assert obs[idx["aim_error_sin"]] == pytest.approx(0.0, abs=1e-6)
    assert obs[idx["aim_error_cos"]] == pytest.approx(1.0, abs=1e-6)
    assert obs[idx["abs_aim_error"]] == pytest.approx(0.0)
    assert obs[idx["target_vx"]] == pytest.approx(0.01)
    assert obs[idx["target_vy"]] == pytest.approx(-0.02)
    assert obs[idx["shot_cooldown"]] == pytest.approx(0.5)

    base = shooter._C["SHOOTER_OBS_BASE_SIZE"]
    per = shooter._C["SHOOTER_OBS_PER_OBSTACLE"]
    active = shooter.OBSTACLE_OBSERVATION_OFFSETS["active"]
    for obstacle_idx in range(shooter.MAX_OBSTACLES):
        start = base + obstacle_idx * per
        assert obs[start : start + per].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
        assert obs[start + active] == 0.0


def test_observation_layout_hides_target_fields_when_occluded(lib, env):
    set_clear_fixture(lib, env)
    lib.shooter_test_set_num_obstacles(env, 1)
    lib.shooter_test_set_obstacle(env, 0, 0.45, 0.40, 0.10, 0.20)
    lib.shooter_test_compute(env)
    obs = obs_array(lib, env)
    idx = shooter.OBSERVATION_INDICES

    assert obs[idx["target_visible"]] == 0.0
    assert obs[idx["target_dx"]] == 0.0
    assert obs[idx["target_dy"]] == 0.0
    assert obs[idx["target_distance"]] == 0.0
    assert obs[idx["aim_error_sin"]] == 0.0
    assert obs[idx["aim_error_cos"]] == 1.0
    assert obs[idx["abs_aim_error"]] == 0.0
    assert obs[idx["target_vx"]] == 0.0
    assert obs[idx["target_vy"]] == 0.0
    assert obs[idx["heading_sin"]] == pytest.approx(0.0, abs=1e-6)
    assert obs[idx["heading_cos"]] == pytest.approx(1.0, abs=1e-6)

    base = shooter._C["SHOOTER_OBS_BASE_SIZE"]
    off = shooter.OBSTACLE_OBSERVATION_OFFSETS
    assert obs[base + off["x"]] == pytest.approx(0.45)
    assert obs[base + off["y"]] == pytest.approx(0.40)
    assert obs[base + off["w"]] == pytest.approx(0.10)
    assert obs[base + off["h"]] == pytest.approx(0.20)
    assert obs[base + off["active"]] == 1.0


def test_same_seed_reset_is_reproducible(lib):
    env_a = lib.shooter_test_make(9876, shooter.TARGET_MODES["bounce"], 2)
    env_b = lib.shooter_test_make(9876, shooter.TARGET_MODES["bounce"], 2)
    try:
        lib.shooter_test_reset(env_a)
        lib.shooter_test_reset(env_b)

        np.testing.assert_array_equal(obs_array(lib, env_a), obs_array(lib, env_b))
    finally:
        lib.shooter_test_free(env_a)
        lib.shooter_test_free(env_b)


def test_same_seed_and_actions_are_reproducible_across_steps(lib):
    env_a = lib.shooter_test_make(4321, shooter.TARGET_MODES["random"], 2)
    env_b = lib.shooter_test_make(4321, shooter.TARGET_MODES["random"], 2)
    actions = [
        (
            i % len(shooter.TURN_ACTIONS),
            (i // 3) % len(shooter.SHOOT_ACTIONS),
            (i // 5) % len(shooter.MOVE_ACTIONS),
        )
        for i in range(40)
    ]
    try:
        lib.shooter_test_reset(env_a)
        lib.shooter_test_reset(env_b)
        for turn, shoot_action, move in actions:
            lib.shooter_test_step(env_a, turn, shoot_action, move)
            lib.shooter_test_step(env_b, turn, shoot_action, move)

            np.testing.assert_array_equal(obs_array(lib, env_a), obs_array(lib, env_b))
            assert lib.shooter_test_reward(env_a) == lib.shooter_test_reward(env_b)
            assert lib.shooter_test_terminal(env_a) == lib.shooter_test_terminal(env_b)
    finally:
        lib.shooter_test_free(env_a)
        lib.shooter_test_free(env_b)


def test_shooting_aligned_visible_target_scores_hit(lib, env):
    set_clear_fixture(lib, env)
    lib.shooter_test_set_ticks_since_shot(env, 10)
    lib.shooter_test_set_previous_abs_error(env, 0.0)

    lib.shooter_test_step(
        env,
        shooter.TURN_ACTIONS["noop"],
        shooter.SHOOT_ACTIONS["shoot"],
        shooter.MOVE_ACTIONS["noop"],
    )

    assert lib.shooter_test_hits(env) == 1
    assert lib.shooter_test_reward(env) == pytest.approx(1.0 - 0.002, abs=1e-6)
    assert lib.shooter_test_ticks_since_shot(env) == 0
