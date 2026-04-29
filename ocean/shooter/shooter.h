#pragma once

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "raylib.h"

#ifndef NDEBUG
#include <assert.h>
#define SHOOTER_ASSERT(cond) assert(cond)
#else
#define SHOOTER_ASSERT(cond) ((void)0)
#endif

#define SHOOTER_PI 3.14159265358979323846f
#define SHOOTER_MAX_OBSTACLES 4
#define SHOOTER_OBS_BASE_SIZE 14
#define SHOOTER_OBS_PER_OBSTACLE 5
#define SHOOTER_OBS_SIZE (SHOOTER_OBS_BASE_SIZE + SHOOTER_MAX_OBSTACLES * SHOOTER_OBS_PER_OBSTACLE)
#define SHOOTER_NUM_TURN_ACTIONS 5
#define SHOOTER_NUM_SHOOT_ACTIONS 2
#define SHOOTER_NUM_MOVE_ACTIONS 5
#define SHOOTER_AGENT_RADIUS 0.02f
#define SHOOTER_MAX_RESET_ATTEMPTS 64

enum {
    SHOOTER_TARGET_BOUNCE = 0,
    SHOOTER_TARGET_RANDOM = 1,
    SHOOTER_TARGET_FLEE = 2,
    SHOOTER_TARGET_STATIONARY = 3,
};

enum {
    SHOOTER_HARD_LEFT = 0,
    SHOOTER_SOFT_LEFT = 1,
    SHOOTER_NOOP = 2,
    SHOOTER_SOFT_RIGHT = 3,
    SHOOTER_HARD_RIGHT = 4,
};

enum {
    SHOOTER_HOLD_FIRE = 0,
    SHOOTER_SHOOT = 1,
};

enum {
    SHOOTER_MOVE_NOOP = 0,
    SHOOTER_MOVE_UP = 1,
    SHOOTER_MOVE_DOWN = 2,
    SHOOTER_MOVE_LEFT = 3,
    SHOOTER_MOVE_RIGHT = 4,
};

enum {
    SHOOTER_OBS_AGENT_X = 0,
    SHOOTER_OBS_AGENT_Y,
    SHOOTER_OBS_TARGET_VISIBLE,
    SHOOTER_OBS_TARGET_DX,
    SHOOTER_OBS_TARGET_DY,
    SHOOTER_OBS_TARGET_DISTANCE,
    SHOOTER_OBS_HEADING_SIN,
    SHOOTER_OBS_HEADING_COS,
    SHOOTER_OBS_AIM_ERROR_SIN,
    SHOOTER_OBS_AIM_ERROR_COS,
    SHOOTER_OBS_ABS_AIM_ERROR,
    SHOOTER_OBS_TARGET_VX,
    SHOOTER_OBS_TARGET_VY,
    SHOOTER_OBS_SHOT_COOLDOWN,
};

enum {
    SHOOTER_OBS_OBSTACLE_X = 0,
    SHOOTER_OBS_OBSTACLE_Y,
    SHOOTER_OBS_OBSTACLE_W,
    SHOOTER_OBS_OBSTACLE_H,
    SHOOTER_OBS_OBSTACLE_ACTIVE,
};

typedef struct {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
} Log;

typedef struct {
    float x;
    float y;
    float w;
    float h;
} Obstacle;

typedef struct {
    float x;
    float y;
    float vx;
    float vy;
    float r;
    int walk_timer;
} Target;

typedef struct {
    float x;
    float y;
    float heading;
    float heading_vel;
    int ticks_since_reward;
    int hits_since_reset;
    int ticks_since_shot;
    float previous_abs_error;
    float episode_return;
} Agent;

typedef struct {
    Log log;
    float* observations;
    float* actions;
    float* rewards;
    float* terminals;
    int num_agents;
    int tick;
    int max_steps;
    int width;
    int height;
    int shot_cooldown;
    int num_obstacles;
    int target_mode;
    float target_vel;
    float target_radius;
    float obstacle_min_width;
    float obstacle_max_width;
    float obstacle_min_height;
    float obstacle_max_height;
    float move_speed;
    float soft_turn_rate;
    float hard_turn_rate;
    float shot_cost;
    float cooldown_penalty;
    float aim_reward_scale;
    Agent agent;
    Target target;
    Obstacle obstacles[SHOOTER_MAX_OBSTACLES];
    unsigned int rng;
} Shooter;

static inline unsigned int shooter_rng_next(Shooter* env) {
    env->rng = 1664525u * env->rng + 1013904223u;
    return env->rng;
}

static inline float shooter_randf(Shooter* env) {
    return (float)(shooter_rng_next(env) >> 8) * (1.0f / 16777216.0f);
}

static inline float shooter_clip(float min, float max, float val) {
    if (val < min) return min;
    if (val > max) return max;
    return val;
}

static inline float shooter_wrap_angle(float angle) {
    angle = fmodf(angle, 2.0f * SHOOTER_PI);
    if (angle < 0.0f) {
        angle += 2.0f * SHOOTER_PI;
    }
    return angle;
}

static inline float shooter_angle_diff(float a, float b) {
    float diff = fmodf(a - b + SHOOTER_PI, 2.0f * SHOOTER_PI);
    if (diff < 0.0f) {
        diff += 2.0f * SHOOTER_PI;
    }
    return diff - SHOOTER_PI;
}

static inline float shooter_aim_error(Shooter* env) {
    float desired = atan2f(env->target.y - env->agent.y, env->target.x - env->agent.x);
    return shooter_angle_diff(env->agent.heading, desired);
}

static inline int shooter_point_in_obstacle(Obstacle* o, float x, float y, float radius) {
    return x >= o->x - radius && x <= o->x + o->w + radius
        && y >= o->y - radius && y <= o->y + o->h + radius;
}

static inline int shooter_target_in_obstacle(Shooter* env, float x, float y) {
    for (int i = 0; i < env->num_obstacles; i++) {
        if (shooter_point_in_obstacle(&env->obstacles[i], x, y, env->target_radius)) {
            return 1;
        }
    }
    return 0;
}

static inline int shooter_agent_in_obstacle(Shooter* env, float x, float y) {
    for (int i = 0; i < env->num_obstacles; i++) {
        if (shooter_point_in_obstacle(&env->obstacles[i], x, y, SHOOTER_AGENT_RADIUS)) {
            return 1;
        }
    }
    return 0;
}

static inline int shooter_segment_obstacle_t(
        Obstacle* o, float x0, float y0, float x1, float y1, float* out_t) {
    float tmin = 0.0f;
    float tmax = 1.0f;
    float dx = x1 - x0;
    float dy = y1 - y0;
    float min_x = o->x;
    float max_x = o->x + o->w;
    float min_y = o->y;
    float max_y = o->y + o->h;

    if (fabsf(dx) < 1e-8f) {
        if (x0 < min_x || x0 > max_x) return 0;
    } else {
        float inv = 1.0f / dx;
        float t1 = (min_x - x0) * inv;
        float t2 = (max_x - x0) * inv;
        if (t1 > t2) {
            float tmp = t1; t1 = t2; t2 = tmp;
        }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return 0;
    }

    if (fabsf(dy) < 1e-8f) {
        if (y0 < min_y || y0 > max_y) return 0;
    } else {
        float inv = 1.0f / dy;
        float t1 = (min_y - y0) * inv;
        float t2 = (max_y - y0) * inv;
        if (t1 > t2) {
            float tmp = t1; t1 = t2; t2 = tmp;
        }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return 0;
    }

    if (tmax >= 0.0f && tmin <= 1.0f) {
        *out_t = tmin < 0.0f ? 0.0f : tmin;
        return 1;
    }
    return 0;
}

static inline int shooter_segment_intersects_obstacle(
        Obstacle* o, float x0, float y0, float x1, float y1) {
    float unused;
    return shooter_segment_obstacle_t(o, x0, y0, x1, y1, &unused);
}

static inline float shooter_ray_arena_exit_t(float x, float y, float dx, float dy) {
    float t = 1e9f;
    if (dx > 1e-8f) {
        t = fminf(t, (1.0f - x) / dx);
    } else if (dx < -1e-8f) {
        t = fminf(t, -x / dx);
    }
    if (dy > 1e-8f) {
        t = fminf(t, (1.0f - y) / dy);
    } else if (dy < -1e-8f) {
        t = fminf(t, -y / dy);
    }
    return t < 0.0f ? 0.0f : t;
}

static inline int shooter_line_of_sight(Shooter* env) {
    Agent* a = &env->agent;
    Target* t = &env->target;
    for (int i = 0; i < env->num_obstacles; i++) {
        if (shooter_segment_intersects_obstacle(&env->obstacles[i], a->x, a->y, t->x, t->y)) {
            return 0;
        }
    }
    return 1;
}

static inline void init(Shooter* env) {
    memset(&env->log, 0, sizeof(Log));
    env->tick = 0;
}

static inline void shooter_check_invariants(Shooter* env) {
#ifndef NDEBUG
    SHOOTER_ASSERT(env != NULL);
    SHOOTER_ASSERT(env->observations != NULL);
    SHOOTER_ASSERT(env->rewards != NULL);
    SHOOTER_ASSERT(env->terminals != NULL);

    SHOOTER_ASSERT(env->num_agents == 1);
    SHOOTER_ASSERT(env->num_obstacles >= 0);
    SHOOTER_ASSERT(env->num_obstacles <= SHOOTER_MAX_OBSTACLES);
    SHOOTER_ASSERT(env->max_steps > 0);
    SHOOTER_ASSERT(env->shot_cooldown >= 0);
    SHOOTER_ASSERT(env->target_radius >= 0.0f);
    SHOOTER_ASSERT(env->target_radius <= 0.5f);

    SHOOTER_ASSERT(isfinite(env->agent.x));
    SHOOTER_ASSERT(isfinite(env->agent.y));
    SHOOTER_ASSERT(isfinite(env->agent.heading));
    SHOOTER_ASSERT(isfinite(env->agent.heading_vel));
    SHOOTER_ASSERT(isfinite(env->agent.previous_abs_error));
    SHOOTER_ASSERT(isfinite(env->agent.episode_return));
    SHOOTER_ASSERT(env->agent.x >= 0.0f && env->agent.x <= 1.0f);
    SHOOTER_ASSERT(env->agent.y >= 0.0f && env->agent.y <= 1.0f);
    SHOOTER_ASSERT(env->agent.heading >= 0.0f);
    SHOOTER_ASSERT(env->agent.heading < 2.0f * SHOOTER_PI);
    SHOOTER_ASSERT(env->agent.ticks_since_reward >= 0);
    SHOOTER_ASSERT(env->agent.hits_since_reset >= 0);
    SHOOTER_ASSERT(env->agent.ticks_since_shot >= 0);
    SHOOTER_ASSERT(!shooter_agent_in_obstacle(env, env->agent.x, env->agent.y));

    SHOOTER_ASSERT(isfinite(env->target.x));
    SHOOTER_ASSERT(isfinite(env->target.y));
    SHOOTER_ASSERT(isfinite(env->target.vx));
    SHOOTER_ASSERT(isfinite(env->target.vy));
    SHOOTER_ASSERT(isfinite(env->target.r));
    SHOOTER_ASSERT(env->target.x >= 0.0f && env->target.x <= 1.0f);
    SHOOTER_ASSERT(env->target.y >= 0.1f && env->target.y <= 0.9f);
    SHOOTER_ASSERT(env->target.r == env->target_radius);
    SHOOTER_ASSERT(!shooter_target_in_obstacle(env, env->target.x, env->target.y));

    for (int i = 0; i < env->num_obstacles; i++) {
        Obstacle* o = &env->obstacles[i];
        SHOOTER_ASSERT(isfinite(o->x));
        SHOOTER_ASSERT(isfinite(o->y));
        SHOOTER_ASSERT(isfinite(o->w));
        SHOOTER_ASSERT(isfinite(o->h));
        SHOOTER_ASSERT(o->w > 0.0f);
        SHOOTER_ASSERT(o->h > 0.0f);
        SHOOTER_ASSERT(o->x >= 0.0f);
        SHOOTER_ASSERT(o->y >= 0.0f);
        SHOOTER_ASSERT(o->x + o->w <= 1.0f);
        SHOOTER_ASSERT(o->y + o->h <= 1.0f);
    }

    for (int i = env->num_obstacles; i < SHOOTER_MAX_OBSTACLES; i++) {
        Obstacle* o = &env->obstacles[i];
        SHOOTER_ASSERT(o->x == 0.0f);
        SHOOTER_ASSERT(o->y == 0.0f);
        SHOOTER_ASSERT(o->w == 0.0f);
        SHOOTER_ASSERT(o->h == 0.0f);
    }

    for (int i = 0; i < SHOOTER_OBS_SIZE; i++) {
        SHOOTER_ASSERT(isfinite(env->observations[i]));
    }
    SHOOTER_ASSERT(env->observations[SHOOTER_OBS_TARGET_VISIBLE] == 0.0f
        || env->observations[SHOOTER_OBS_TARGET_VISIBLE] == 1.0f);
    SHOOTER_ASSERT(env->observations[SHOOTER_OBS_ABS_AIM_ERROR] >= 0.0f);
    SHOOTER_ASSERT(env->observations[SHOOTER_OBS_ABS_AIM_ERROR] <= 1.0f);
    SHOOTER_ASSERT(env->observations[SHOOTER_OBS_SHOT_COOLDOWN] >= 0.0f);
    SHOOTER_ASSERT(env->observations[SHOOTER_OBS_SHOT_COOLDOWN] <= 1.0f);

    for (int i = 0; i < SHOOTER_MAX_OBSTACLES; i++) {
        int idx = SHOOTER_OBS_BASE_SIZE + i * SHOOTER_OBS_PER_OBSTACLE;
        float active = i < env->num_obstacles ? 1.0f : 0.0f;
        SHOOTER_ASSERT(env->observations[idx + SHOOTER_OBS_OBSTACLE_ACTIVE] == active);
        if (!active) {
            SHOOTER_ASSERT(env->observations[idx + SHOOTER_OBS_OBSTACLE_X] == 0.0f);
            SHOOTER_ASSERT(env->observations[idx + SHOOTER_OBS_OBSTACLE_Y] == 0.0f);
            SHOOTER_ASSERT(env->observations[idx + SHOOTER_OBS_OBSTACLE_W] == 0.0f);
            SHOOTER_ASSERT(env->observations[idx + SHOOTER_OBS_OBSTACLE_H] == 0.0f);
        }
    }

    SHOOTER_ASSERT(isfinite(env->rewards[0]));
    SHOOTER_ASSERT(env->terminals[0] == 0.0f || env->terminals[0] == 1.0f);
#else
    (void)env;
#endif
}

static inline void compute_observations(Shooter* env) {
    Agent* a = &env->agent;
    Target* t = &env->target;
    float dx = t->x - a->x;
    float dy = t->y - a->y;
    float distance = sqrtf(dx * dx + dy * dy);
    float error = shooter_aim_error(env);
    float abs_error = fabsf(error);
    float visible = (float)shooter_line_of_sight(env);
    float cooldown = env->shot_cooldown <= 0 ? 1.0f :
        shooter_clip(0.0f, 1.0f, (float)a->ticks_since_shot / (float)env->shot_cooldown);
    if (!visible) {
        dx = 0.0f;
        dy = 0.0f;
        distance = 0.0f;
        error = 0.0f;
        abs_error = 0.0f;
    }

    env->observations[SHOOTER_OBS_AGENT_X] = a->x;
    env->observations[SHOOTER_OBS_AGENT_Y] = a->y;
    env->observations[SHOOTER_OBS_TARGET_VISIBLE] = visible;
    env->observations[SHOOTER_OBS_TARGET_DX] = dx;
    env->observations[SHOOTER_OBS_TARGET_DY] = dy;
    env->observations[SHOOTER_OBS_TARGET_DISTANCE] = distance;
    env->observations[SHOOTER_OBS_HEADING_SIN] = sinf(a->heading);
    env->observations[SHOOTER_OBS_HEADING_COS] = cosf(a->heading);
    env->observations[SHOOTER_OBS_AIM_ERROR_SIN] = sinf(error);
    env->observations[SHOOTER_OBS_AIM_ERROR_COS] = cosf(error);
    env->observations[SHOOTER_OBS_ABS_AIM_ERROR] = abs_error / SHOOTER_PI;
    env->observations[SHOOTER_OBS_TARGET_VX] = visible ? t->vx : 0.0f;
    env->observations[SHOOTER_OBS_TARGET_VY] = visible ? t->vy : 0.0f;
    env->observations[SHOOTER_OBS_SHOT_COOLDOWN] = cooldown;

    for (int i = 0; i < SHOOTER_MAX_OBSTACLES; i++) {
        float active = i < env->num_obstacles ? 1.0f : 0.0f;
        Obstacle* o = &env->obstacles[i];
        int idx = SHOOTER_OBS_BASE_SIZE + i * SHOOTER_OBS_PER_OBSTACLE;
        env->observations[idx + SHOOTER_OBS_OBSTACLE_X] = active ? o->x : 0.0f;
        env->observations[idx + SHOOTER_OBS_OBSTACLE_Y] = active ? o->y : 0.0f;
        env->observations[idx + SHOOTER_OBS_OBSTACLE_W] = active ? o->w : 0.0f;
        env->observations[idx + SHOOTER_OBS_OBSTACLE_H] = active ? o->h : 0.0f;
        env->observations[idx + SHOOTER_OBS_OBSTACLE_ACTIVE] = active;
    }

    shooter_check_invariants(env);
}

static inline int reset_obstacles(Shooter* env) {
    for (int i = 0; i < SHOOTER_MAX_OBSTACLES; i++) {
        env->obstacles[i] = (Obstacle){0};
    }

    if (env->num_obstacles > SHOOTER_MAX_OBSTACLES) {
        env->num_obstacles = SHOOTER_MAX_OBSTACLES;
    }
    if (env->num_obstacles < 0) {
        env->num_obstacles = 0;
    }

    for (int i = 0; i < env->num_obstacles; i++) {
        Obstacle* o = &env->obstacles[i];
        float min_w = fminf(env->obstacle_min_width, env->obstacle_max_width);
        float max_w = fmaxf(env->obstacle_min_width, env->obstacle_max_width);
        float min_h = fminf(env->obstacle_min_height, env->obstacle_max_height);
        float max_h = fmaxf(env->obstacle_min_height, env->obstacle_max_height);

        int placed = 0;
        for (int attempt = 0; attempt < SHOOTER_MAX_RESET_ATTEMPTS && !placed; attempt++) {
            o->w = min_w + shooter_randf(env) * (max_w - min_w);
            o->h = min_h + shooter_randf(env) * (max_h - min_h);
            o->w = shooter_clip(0.02f, 0.95f, o->w);
            o->h = shooter_clip(0.02f, 0.75f, o->h);
            o->x = shooter_randf(env) * (1.0f - o->w);
            o->y = 0.1f + shooter_randf(env) * (0.8f - o->h);
            placed = 1;
            for (int j = 0; j < i; j++) {
                Obstacle* p = &env->obstacles[j];
                int separated = o->x + o->w < p->x || p->x + p->w < o->x
                    || o->y + o->h < p->y || p->y + p->h < o->y;
                if (!separated) {
                    placed = 0;
                    break;
                }
            }
        }
        if (!placed) {
            return 0;
        }
    }
    return 1;
}

static inline int reset_agent(Shooter* env, int clear_terminal) {
    Agent* a = &env->agent;
    int placed = 0;
    for (int attempt = 0; attempt < SHOOTER_MAX_RESET_ATTEMPTS && !placed; attempt++) {
        a->x = shooter_randf(env);
        a->y = shooter_randf(env);
        placed = !shooter_agent_in_obstacle(env, a->x, a->y);
    }
    if (!placed) {
        return 0;
    }
    a->heading = shooter_randf(env) * 2.0f * SHOOTER_PI;
    a->heading_vel = 0.0f;
    a->ticks_since_reward = 0;
    a->hits_since_reset = 0;
    a->ticks_since_shot = env->shot_cooldown;
    a->episode_return = 0.0f;

    env->tick = 0;
    env->rewards[0] = 0.0f;
    if (clear_terminal) {
        env->terminals[0] = 0.0f;
    }
    return 1;
}

static inline int reset_target(Shooter* env) {
    Target* t = &env->target;
    int placed = 0;
    for (int attempt = 0; attempt < SHOOTER_MAX_RESET_ATTEMPTS && !placed; attempt++) {
        t->x = shooter_randf(env);
        t->y = shooter_randf(env);
        placed = t->y >= 0.1f && t->y <= 0.9f && !shooter_target_in_obstacle(env, t->x, t->y);
    }
    if (!placed) {
        return 0;
    }
    t->vx = 0.0f;
    t->vy = env->target_mode == SHOOTER_TARGET_BOUNCE ? env->target_vel : 0.0f;
    t->r = env->target_radius;
    t->walk_timer = 0;
    return 1;
}

static inline void reset_aim_error(Shooter* env) {
    env->agent.previous_abs_error = fabsf(shooter_aim_error(env));
}

static inline void add_log(Shooter* env) {
    float hits = (float)env->agent.hits_since_reset;
    env->log.perf += hits / (float)env->max_steps;
    env->log.score += hits;
    env->log.episode_return += env->agent.episode_return;
    env->log.episode_length += (float)env->tick;
    env->log.n += 1.0f;
}

static inline void reset_fallback_layout(Shooter* env, int clear_terminal) {
    fprintf(stderr,
        "shooter: random obstacle placement failed after %d attempts; using deterministic fallback layout with %d obstacles\n",
        SHOOTER_MAX_RESET_ATTEMPTS,
        env->num_obstacles
    );

    for (int i = 0; i < SHOOTER_MAX_OBSTACLES; i++) {
        env->obstacles[i] = (Obstacle){0};
    }

    static const Obstacle fallback_obstacles[SHOOTER_MAX_OBSTACLES] = {
        {0.42f, 0.28f, 0.08f, 0.12f},
        {0.42f, 0.60f, 0.08f, 0.12f},
        {0.62f, 0.28f, 0.08f, 0.12f},
        {0.62f, 0.60f, 0.08f, 0.12f},
    };
    for (int i = 0; i < env->num_obstacles && i < SHOOTER_MAX_OBSTACLES; i++) {
        env->obstacles[i] = fallback_obstacles[i];
    }

    env->agent.x = 0.25f;
    env->agent.y = 0.5f;
    env->agent.heading = 0.0f;
    env->agent.heading_vel = 0.0f;
    env->agent.ticks_since_reward = 0;
    env->agent.hits_since_reset = 0;
    env->agent.ticks_since_shot = env->shot_cooldown;
    env->agent.episode_return = 0.0f;

    env->target.x = 0.75f;
    env->target.y = 0.5f;
    env->target.vx = 0.0f;
    env->target.vy = env->target_mode == SHOOTER_TARGET_BOUNCE ? env->target_vel : 0.0f;
    env->target.r = env->target_radius;
    env->target.walk_timer = 0;

    env->tick = 0;
    env->rewards[0] = 0.0f;
    if (clear_terminal) {
        env->terminals[0] = 0.0f;
    }
}

static inline void reset_layout(Shooter* env, int clear_terminal) {
    for (int attempt = 0; attempt < SHOOTER_MAX_RESET_ATTEMPTS; attempt++) {
        if (reset_obstacles(env)
                && reset_agent(env, clear_terminal)
                && reset_target(env)) {
            return;
        }
    }
    reset_fallback_layout(env, clear_terminal);
}

void c_reset(Shooter* env) {
    memset(env->observations, 0, SHOOTER_OBS_SIZE * sizeof(float));
    reset_layout(env, 1);
    reset_aim_error(env);
    compute_observations(env);
}

static inline void target_pick_random_walk_velocity(Shooter* env) {
    Target* t = &env->target;
    float angle = shooter_randf(env) * 2.0f * SHOOTER_PI;
    t->vx = cosf(angle) * env->target_vel;
    t->vy = sinf(angle) * env->target_vel;
    t->walk_timer = 30 + (int)(shooter_randf(env) * 90.0f);
}

static inline void target_pick_flee_velocity(Shooter* env) {
    Target* t = &env->target;
    Agent* a = &env->agent;
    float dx = t->x - a->x;
    float dy = t->y - a->y;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist < 1e-5f) {
        float angle = shooter_randf(env) * 2.0f * SHOOTER_PI;
        dx = cosf(angle);
        dy = sinf(angle);
        dist = 1.0f;
    }
    t->vx = env->target_vel * dx / dist;
    t->vy = env->target_vel * dy / dist;
}

static inline int target_try_move(Shooter* env, float vx, float vy) {
    Target* t = &env->target;
    float next_x = shooter_clip(env->target_radius, 1.0f - env->target_radius, t->x + vx);
    float next_y = shooter_clip(0.1f, 0.9f, t->y + vy);
    if (shooter_target_in_obstacle(env, next_x, next_y)) {
        return 0;
    }
    t->x = next_x;
    t->y = next_y;
    return 1;
}

static inline void update_target(Shooter* env) {
    Target* t = &env->target;

    if (env->target_mode == SHOOTER_TARGET_STATIONARY || env->target_vel == 0.0f) {
        t->vx = 0.0f;
        t->vy = 0.0f;
        return;
    }

    if (env->target_mode == SHOOTER_TARGET_RANDOM) {
        t->walk_timer -= 1;
        if (t->walk_timer <= 0) {
            target_pick_random_walk_velocity(env);
        }
        if (!target_try_move(env, t->vx, t->vy)) {
            target_pick_random_walk_velocity(env);
            target_try_move(env, t->vx, t->vy);
        }
        return;
    }

    if (env->target_mode == SHOOTER_TARGET_FLEE) {
        target_pick_flee_velocity(env);
        if (!target_try_move(env, t->vx, t->vy)) {
            float old_vx = t->vx;
            t->vx = t->vy;
            t->vy = -old_vx;
            if (!target_try_move(env, t->vx, t->vy)) {
                t->vx = -t->vx;
                t->vy = -t->vy;
                target_try_move(env, t->vx, t->vy);
            }
        }
        return;
    }

    if (!target_try_move(env, 0.0f, t->vy)) {
        t->vy *= -1.0f;
        target_try_move(env, 0.0f, t->vy);
    }
    t->vx = 0.0f;
}

void c_step(Shooter* env) {
    env->rewards[0] = 0.0f;
    env->terminals[0] = 0.0f;
    env->tick += 1;

    Agent* agent = &env->agent;
    Target* target = &env->target;
    int turn_action = (int)env->actions[0];
    int shoot_action = (int)env->actions[1];
    int move_action = (int)env->actions[2];
    agent->ticks_since_reward += 1;
    agent->ticks_since_shot += 1;

    float next_x = agent->x;
    float next_y = agent->y;
    if (move_action == SHOOTER_MOVE_UP) {
        next_y -= env->move_speed;
    } else if (move_action == SHOOTER_MOVE_DOWN) {
        next_y += env->move_speed;
    } else if (move_action == SHOOTER_MOVE_LEFT) {
        next_x -= env->move_speed;
    } else if (move_action == SHOOTER_MOVE_RIGHT) {
        next_x += env->move_speed;
    }
    next_x = shooter_clip(0.0f, 1.0f, next_x);
    next_y = shooter_clip(0.0f, 1.0f, next_y);
    if (!shooter_agent_in_obstacle(env, next_x, next_y)) {
        agent->x = next_x;
        agent->y = next_y;
    }

    if (turn_action == SHOOTER_HARD_LEFT) {
        agent->heading_vel = env->hard_turn_rate;
    } else if (turn_action == SHOOTER_SOFT_LEFT) {
        agent->heading_vel = env->soft_turn_rate;
    } else if (turn_action == SHOOTER_SOFT_RIGHT) {
        agent->heading_vel = -env->soft_turn_rate;
    } else if (turn_action == SHOOTER_HARD_RIGHT) {
        agent->heading_vel = -env->hard_turn_rate;
    } else {
        agent->heading_vel = 0.0f;
    }
    agent->heading = shooter_wrap_angle(agent->heading + agent->heading_vel);

    float abs_error = fabsf(shooter_aim_error(env));
    int visible = shooter_line_of_sight(env);
    if (visible) {
        env->rewards[0] += env->aim_reward_scale * (agent->previous_abs_error - abs_error);
    }
    agent->previous_abs_error = abs_error;

    if (shoot_action == SHOOTER_SHOOT) {
        if (agent->ticks_since_shot >= env->shot_cooldown) {
            env->rewards[0] -= env->shot_cost;
            agent->ticks_since_shot = 0;

            float direction_x = cosf(agent->heading);
            float direction_y = sinf(agent->heading);
            float vx = target->x - agent->x;
            float vy = target->y - agent->y;
            float along_ray = direction_x * vx + direction_y * vy;
            float mag_v = vx * vx + vy * vy;
            float r_sq = target->r * target->r;

            if (visible && along_ray > 0.0f && mag_v - along_ray * along_ray < r_sq) {
                env->rewards[0] += 1.0f;
                agent->hits_since_reset += 1;
                agent->ticks_since_reward = 0;
                if (!reset_target(env)) {
                    // A target respawn can fail in crowded configs. Rebuild the layout, but keep
                    // the hit's reward/accounting because this step already succeeded.
                    float step_reward = env->rewards[0];
                    float episode_return = agent->episode_return;
                    int tick = env->tick;
                    int hits = agent->hits_since_reset;
                    reset_layout(env, 0);
                    env->rewards[0] = step_reward;
                    env->agent.episode_return = episode_return;
                    env->agent.hits_since_reset = hits;
                    env->tick = tick;
                }
            }
        } else {
            env->rewards[0] -= env->cooldown_penalty;
        }
    }

    agent->episode_return += env->rewards[0];
    if (env->tick >= env->max_steps) {
        env->terminals[0] = 1.0f;
        add_log(env);
        reset_layout(env, 0);
        reset_aim_error(env);
        compute_observations(env);
        return;
    }

    update_target(env);
    reset_aim_error(env);
    compute_observations(env);
}

void c_render(Shooter* env) {
    const float render_scale = 0.5f;
    const float agent_radius = render_scale * SHOOTER_AGENT_RADIUS * env->width;
    const float target_radius = render_scale * env->target_radius * env->width;
    const int shot_flash_frames = 1;

    if (!IsWindowReady()) {
        InitWindow((int)(env->width * render_scale), (int)(env->height * render_scale), "PufferLib Shooter");
        SetTargetFPS(60);
    }

    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }

    Agent* a = &env->agent;
    Target* t = &env->target;

    const float w = env->width * render_scale;
    const float h = env->height * render_scale;
    const float ax = a->x * w;
    const float ay = a->y * h;
    const float tx = t->x * w;
    const float ty = t->y * h;

    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});

    float hx = cosf(a->heading);
    float hy = sinf(a->heading);
    DrawLineEx((Vector2){ax, ay}, (Vector2){ax + hx * 25.0f, ay + hy * 25.0f}, 2.0f, BLACK);
    DrawCircle((int)(ax + hx * 28.0f), (int)(ay + hy * 28.0f), 3.0f, BLACK);

    if (a->ticks_since_shot < shot_flash_frames) {
        float ray_t = shooter_ray_arena_exit_t(a->x, a->y, hx, hy);
        float end_x = a->x + hx * ray_t;
        float end_y = a->y + hy * ray_t;
        float nearest_t = 1.0f;
        for (int i = 0; i < env->num_obstacles; i++) {
            float hit_t;
            if (shooter_segment_obstacle_t(&env->obstacles[i], a->x, a->y, end_x, end_y, &hit_t)
                    && hit_t < nearest_t) {
                nearest_t = hit_t;
            }
        }
        end_x = a->x + (end_x - a->x) * nearest_t;
        end_y = a->y + (end_y - a->y) * nearest_t;
        DrawLineEx((Vector2){ax, ay}, (Vector2){end_x * w, end_y * h}, 3.0f, RED);
    }

    for (int i = 0; i < env->num_obstacles; i++) {
        Obstacle* o = &env->obstacles[i];
        DrawRectangle(
            (int)(o->x * w),
            (int)(o->y * h),
            (int)(o->w * w),
            (int)(o->h * h),
            (Color){80, 90, 96, 255}
        );
    }

    DrawCircle((int)tx, (int)ty, target_radius, BLUE);
    DrawCircle((int)ax, (int)ay, agent_radius, YELLOW);

    EndDrawing();
}

void c_close(Shooter* env) {
    if (IsWindowReady()) {
        CloseWindow();
    }
}
