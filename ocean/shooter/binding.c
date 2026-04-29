#include "shooter.h"
#define OBS_SIZE SHOOTER_OBS_SIZE
#define NUM_ATNS 3
#define ACT_SIZES {SHOOTER_NUM_TURN_ACTIONS, SHOOTER_NUM_SHOOT_ACTIONS, SHOOTER_NUM_MOVE_ACTIONS}
#define OBS_TENSOR_T FloatTensor

#define Env Shooter
#include "vecenv.h"

void my_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->max_steps = (int)dict_get(kwargs, "max_steps")->value;
    env->width = (int)dict_get(kwargs, "width")->value;
    env->height = (int)dict_get(kwargs, "height")->value;
    env->shot_cooldown = (int)dict_get(kwargs, "shot_cooldown")->value;
    env->num_obstacles = (int)dict_get(kwargs, "num_obstacles")->value;
    env->target_mode = (int)dict_get(kwargs, "target_mode")->value;
    env->target_vel = (float)dict_get(kwargs, "target_vel")->value;
    env->target_radius = (float)dict_get(kwargs, "target_radius")->value;
    env->obstacle_min_width = (float)dict_get(kwargs, "obstacle_min_width")->value;
    env->obstacle_max_width = (float)dict_get(kwargs, "obstacle_max_width")->value;
    env->obstacle_min_height = (float)dict_get(kwargs, "obstacle_min_height")->value;
    env->obstacle_max_height = (float)dict_get(kwargs, "obstacle_max_height")->value;
    env->move_speed = (float)dict_get(kwargs, "move_speed")->value;
    env->soft_turn_rate = (float)dict_get(kwargs, "soft_turn_rate")->value;
    env->hard_turn_rate = (float)dict_get(kwargs, "hard_turn_rate")->value;
    env->shot_cost = (float)dict_get(kwargs, "shot_cost")->value;
    env->cooldown_penalty = (float)dict_get(kwargs, "cooldown_penalty")->value;
    env->aim_reward_scale = (float)dict_get(kwargs, "aim_reward_scale")->value;
    init(env);
}

void my_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
}
