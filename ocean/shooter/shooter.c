#include <time.h>
#include "shooter.h"

static int human_action(void) {
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) {
        return IsKeyDown(KEY_LEFT_SHIFT) ? SHOOTER_SOFT_LEFT : SHOOTER_HARD_LEFT;
    }
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) {
        return IsKeyDown(KEY_LEFT_SHIFT) ? SHOOTER_SOFT_RIGHT : SHOOTER_HARD_RIGHT;
    }
    return SHOOTER_NOOP;
}

int main(void) {
    Shooter env = {
        .num_agents = 1,
        .max_steps = 1000,
        .width = 1024,
        .height = 1024,
        .shot_cooldown = 20,
        .num_obstacles = 2,
        .target_mode = SHOOTER_TARGET_BOUNCE,
        .target_vel = 0.001f,
        .target_radius = 0.02f,
        .obstacle_min_width = 0.06f,
        .obstacle_max_width = 0.32f,
        .obstacle_min_height = 0.06f,
        .obstacle_max_height = 0.32f,
        .move_speed = 0.01f,
        .soft_turn_rate = 0.01f,
        .hard_turn_rate = 0.04f,
        .shot_cost = 0.005f,
        .cooldown_penalty = 0.01f,
        .aim_reward_scale = 0.01f,
        .rng = (unsigned int)time(NULL),
    };

    env.observations = (float*)calloc(SHOOTER_OBS_SIZE, sizeof(float));
    env.actions = (float*)calloc(3, sizeof(float));
    env.rewards = (float*)calloc(1, sizeof(float));
    env.terminals = (float*)calloc(1, sizeof(float));

    init(&env);
    c_reset(&env);

    while (!WindowShouldClose()) {
        if (IsKeyDown(KEY_LEFT_CONTROL)) {
            env.actions[0] = (float)human_action();
            env.actions[1] = IsKeyPressed(KEY_SPACE) ? SHOOTER_SHOOT : SHOOTER_HOLD_FIRE;
            env.actions[2] = SHOOTER_MOVE_NOOP;
            if (IsKeyDown(KEY_W)) env.actions[2] = SHOOTER_MOVE_UP;
            if (IsKeyDown(KEY_S)) env.actions[2] = SHOOTER_MOVE_DOWN;
            if (IsKeyDown(KEY_Q)) env.actions[2] = SHOOTER_MOVE_LEFT;
            if (IsKeyDown(KEY_E)) env.actions[2] = SHOOTER_MOVE_RIGHT;
        } else {
            env.actions[0] = (float)(rand_r(&env.rng) % SHOOTER_NUM_TURN_ACTIONS);
            env.actions[1] = (float)(rand_r(&env.rng) % SHOOTER_NUM_SHOOT_ACTIONS);
            env.actions[2] = (float)(rand_r(&env.rng) % SHOOTER_NUM_MOVE_ACTIONS);
        }

        c_step(&env);
        c_render(&env);
    }

    c_close(&env);
    free(env.observations);
    free(env.actions);
    free(env.rewards);
    free(env.terminals);
    return 0;
}
