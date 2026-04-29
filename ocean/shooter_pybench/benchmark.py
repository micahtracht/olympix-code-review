from __future__ import annotations

import argparse
import time

import numpy as np

from .env import (
    NUM_MOVE_ACTIONS,
    NUM_SHOOT_ACTIONS,
    NUM_TURN_ACTIONS,
    OBSERVATION_SIZE,
    ShooterConfig,
    VectorShooter,
)


def _make_config(args: argparse.Namespace) -> ShooterConfig:
    return ShooterConfig(
        max_steps=args.max_steps,
        shot_cooldown=args.shot_cooldown,
        num_obstacles=args.num_obstacles,
        target_mode=args.target_mode,
        target_vel=args.target_vel,
        target_radius=args.target_radius,
        move_speed=args.move_speed,
        soft_turn_rate=args.soft_turn_rate,
        hard_turn_rate=args.hard_turn_rate,
        shot_cost=args.shot_cost,
        cooldown_penalty=args.cooldown_penalty,
        aim_reward_scale=args.aim_reward_scale,
    )


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def benchmark_env(args: argparse.Namespace) -> None:
    env = VectorShooter(args.num_envs, seed=args.seed, config=_make_config(args))
    rng = np.random.default_rng(args.seed)
    actions = np.zeros((args.num_envs, 3), dtype=np.int64)

    total_steps = args.steps * args.num_envs
    print(
        f"mode=env num_envs={args.num_envs} iterations={args.steps} "
        f"steps={total_steps}",
        flush=True,
    )

    for _ in range(args.warmup_steps):
        actions[:, 0] = rng.integers(NUM_TURN_ACTIONS, size=args.num_envs)
        actions[:, 1] = rng.integers(NUM_SHOOT_ACTIONS, size=args.num_envs)
        actions[:, 2] = rng.integers(NUM_MOVE_ACTIONS, size=args.num_envs)
        env.step(actions)

    start = time.perf_counter()
    last_progress = start
    for step in range(args.steps):
        actions[:, 0] = rng.integers(NUM_TURN_ACTIONS, size=args.num_envs)
        actions[:, 1] = rng.integers(NUM_SHOOT_ACTIONS, size=args.num_envs)
        actions[:, 2] = rng.integers(NUM_MOVE_ACTIONS, size=args.num_envs)
        env.step(actions)
        now = time.perf_counter()
        if args.progress and now - last_progress >= args.progress:
            completed = (step + 1) * args.num_envs
            print(
                f"progress={completed / total_steps:.1%} "
                f"sps={completed / (now - start):,.0f}",
                flush=True,
            )
            last_progress = now
    elapsed = time.perf_counter() - start

    print(f"elapsed={elapsed:.3f}s sps={total_steps / elapsed:,.0f}")
    print(f"logs={env.log()}")


def benchmark_train(args: argparse.Namespace) -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.distributions import Categorical
    except ImportError as exc:
        raise SystemExit(
            "Training benchmark requires torch. Install with `uv sync --extra bench`."
        ) from exc

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")

    class Policy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Linear(OBSERVATION_SIZE, args.hidden_size),
                nn.ReLU(),
                nn.Linear(args.hidden_size, args.hidden_size),
                nn.ReLU(),
            )
            self.turn = nn.Linear(args.hidden_size, NUM_TURN_ACTIONS)
            self.shoot = nn.Linear(args.hidden_size, NUM_SHOOT_ACTIONS)
            self.move = nn.Linear(args.hidden_size, NUM_MOVE_ACTIONS)
            self.value = nn.Linear(args.hidden_size, 1)

        def forward(self, obs):
            hidden = self.body(obs)
            return (
                self.turn(hidden),
                self.shoot(hidden),
                self.move(hidden),
                self.value(hidden).squeeze(-1),
            )

    env = VectorShooter(args.num_envs, seed=args.seed, config=_make_config(args))
    policy = Policy().to(args.device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)
    obs = env.observations
    total_steps = args.steps * args.num_envs
    print(
        f"mode=train device={args.device} num_envs={args.num_envs} "
        f"iterations={args.steps} steps={total_steps}",
        flush=True,
    )

    def train_step(update: bool) -> None:
        nonlocal obs
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=args.device)
        turn_logits, shoot_logits, move_logits, value = policy(obs_t)
        turn_dist = Categorical(logits=turn_logits)
        shoot_dist = Categorical(logits=shoot_logits)
        move_dist = Categorical(logits=move_logits)
        turn = turn_dist.sample()
        shoot = shoot_dist.sample()
        move = move_dist.sample()
        action_t = torch.stack((turn, shoot, move), dim=1)

        actions = action_t.detach().cpu().numpy().astype(np.int64, copy=False)
        obs, reward_np, terminal_np, _, _ = env.step(actions)
        reward = torch.as_tensor(reward_np, dtype=torch.float32, device=args.device)
        terminal = torch.as_tensor(terminal_np, dtype=torch.float32, device=args.device)
        advantage = reward - value.detach()
        logprob = (
            turn_dist.log_prob(turn)
            + shoot_dist.log_prob(shoot)
            + move_dist.log_prob(move)
        )
        entropy = (
            turn_dist.entropy() + shoot_dist.entropy() + move_dist.entropy()
        ).mean()
        policy_loss = -(logprob * advantage).mean()
        value_loss = F.mse_loss(value, reward)
        terminal_bonus = terminal.mean() * 0.0
        loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy + terminal_bonus

        if update:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            opt.step()

    for i in range(args.warmup_steps):
        train_step(update=(i % args.train_every == 0))
    _sync(args.device)

    start = time.perf_counter()
    last_progress = start
    for i in range(args.steps):
        train_step(update=(i % args.train_every == 0))
        now = time.perf_counter()
        if args.progress and now - last_progress >= args.progress:
            completed = (i + 1) * args.num_envs
            print(
                f"progress={completed / total_steps:.1%} "
                f"sps={completed / (now - start):,.0f}",
                flush=True,
            )
            last_progress = now
    _sync(args.device)
    elapsed = time.perf_counter() - start

    print(f"elapsed={elapsed:.3f}s sps={total_steps / elapsed:,.0f}")
    print(f"logs={env.log()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the vectorized shooter env")
    parser.add_argument("--mode", choices=["env", "train"], default="env")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument(
        "--progress",
        type=float,
        default=2.0,
        help="Print progress every N seconds. Set 0 to disable.",
    )
    parser.add_argument("--seed", type=int, default=73)

    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--shot-cooldown", type=int, default=10)
    parser.add_argument("--num-obstacles", type=int, default=2)
    parser.add_argument("--target-mode", type=int, default=0)
    parser.add_argument("--target-vel", type=float, default=0.002)
    parser.add_argument("--target-radius", type=float, default=0.02)
    parser.add_argument("--move-speed", type=float, default=0.01)
    parser.add_argument("--soft-turn-rate", type=float, default=0.01)
    parser.add_argument("--hard-turn-rate", type=float, default=0.04)
    parser.add_argument("--shot-cost", type=float, default=0.002)
    parser.add_argument("--cooldown-penalty", type=float, default=0.01)
    parser.add_argument("--aim-reward-scale", type=float, default=0.01)

    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--train-every", type=int, default=1)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "env":
        benchmark_env(args)
    else:
        benchmark_train(args)


if __name__ == "__main__":
    main()
