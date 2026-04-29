"""Metadata and helper commands for the PufferLib V4 shooter env."""

from __future__ import annotations

import argparse
import ast
import operator
import re
import subprocess
from pathlib import Path

ENV_NAME = "shooter"


_HEADER_PATH = Path(__file__).with_name("shooter.h")
_DEFINE_RE = re.compile(r"^#define\s+(SHOOTER_[A-Z0-9_]+)\s+(.+)$")
_ENUM_START_RE = re.compile(r"^\s*enum\s*\{\s*$")
_ENUM_ASSIGN_RE = re.compile(r"^\s*(SHOOTER_[A-Z0-9_]+)\s*=\s*([^,]+),?\s*$")
_ENUM_VALUE_RE = re.compile(r"^\s*(SHOOTER_[A-Z0-9_]+),?\s*$")
_ENUM_END_RE = re.compile(r"^\s*\};\s*$")
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
}


def _eval_int_expr(expr: str, constants: dict[str, int]) -> int:
    tree = ast.parse(expr, mode="eval")

    def visit(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            return constants[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError(f"Unsupported C constant expression: {expr}")

    return visit(tree)


def _load_c_constants() -> dict[str, int]:
    constants: dict[str, int] = {}
    enum_next: int | None = None
    for line in _HEADER_PATH.read_text().splitlines():
        define = _DEFINE_RE.match(line)
        if define is not None:
            name, expr = define.groups()
            try:
                constants[name] = _eval_int_expr(expr, constants)
            except (KeyError, SyntaxError, ValueError):
                continue
            continue

        if _ENUM_START_RE.match(line):
            enum_next = 0
            continue

        if enum_next is not None and _ENUM_END_RE.match(line):
            enum_next = None
            continue

        enum_assign = _ENUM_ASSIGN_RE.match(line)
        if enum_assign is not None:
            name, expr = enum_assign.groups()
            enum_next = _eval_int_expr(expr, constants)
            constants[name] = enum_next
            enum_next += 1
            continue

        enum_value = _ENUM_VALUE_RE.match(line)
        if enum_next is not None and enum_value is not None:
            name = enum_value.group(1)
            constants[name] = enum_next
            enum_next += 1
    return constants


_C = _load_c_constants()

OBSERVATION_SIZE = _C["SHOOTER_OBS_SIZE"]
MAX_OBSTACLES = _C["SHOOTER_MAX_OBSTACLES"]
TARGET_MODES = {
    "bounce": _C["SHOOTER_TARGET_BOUNCE"],
    "random": _C["SHOOTER_TARGET_RANDOM"],
    "flee": _C["SHOOTER_TARGET_FLEE"],
    "stationary": _C["SHOOTER_TARGET_STATIONARY"],
}
TURN_ACTIONS = {
    "hard_left": _C["SHOOTER_HARD_LEFT"],
    "soft_left": _C["SHOOTER_SOFT_LEFT"],
    "noop": _C["SHOOTER_NOOP"],
    "soft_right": _C["SHOOTER_SOFT_RIGHT"],
    "hard_right": _C["SHOOTER_HARD_RIGHT"],
}
SHOOT_ACTIONS = {
    "hold_fire": _C["SHOOTER_HOLD_FIRE"],
    "shoot": _C["SHOOTER_SHOOT"],
}
MOVE_ACTIONS = {
    "noop": _C["SHOOTER_MOVE_NOOP"],
    "up": _C["SHOOTER_MOVE_UP"],
    "down": _C["SHOOTER_MOVE_DOWN"],
    "left": _C["SHOOTER_MOVE_LEFT"],
    "right": _C["SHOOTER_MOVE_RIGHT"],
}
OBSERVATION_INDICES = {
    "agent_x": _C["SHOOTER_OBS_AGENT_X"],
    "agent_y": _C["SHOOTER_OBS_AGENT_Y"],
    "target_visible": _C["SHOOTER_OBS_TARGET_VISIBLE"],
    "target_dx": _C["SHOOTER_OBS_TARGET_DX"],
    "target_dy": _C["SHOOTER_OBS_TARGET_DY"],
    "target_distance": _C["SHOOTER_OBS_TARGET_DISTANCE"],
    "heading_sin": _C["SHOOTER_OBS_HEADING_SIN"],
    "heading_cos": _C["SHOOTER_OBS_HEADING_COS"],
    "aim_error_sin": _C["SHOOTER_OBS_AIM_ERROR_SIN"],
    "aim_error_cos": _C["SHOOTER_OBS_AIM_ERROR_COS"],
    "abs_aim_error": _C["SHOOTER_OBS_ABS_AIM_ERROR"],
    "target_vx": _C["SHOOTER_OBS_TARGET_VX"],
    "target_vy": _C["SHOOTER_OBS_TARGET_VY"],
    "shot_cooldown": _C["SHOOTER_OBS_SHOT_COOLDOWN"],
}
OBSTACLE_OBSERVATION_OFFSETS = {
    "x": _C["SHOOTER_OBS_OBSTACLE_X"],
    "y": _C["SHOOTER_OBS_OBSTACLE_Y"],
    "w": _C["SHOOTER_OBS_OBSTACLE_W"],
    "h": _C["SHOOTER_OBS_OBSTACLE_H"],
    "active": _C["SHOOTER_OBS_OBSTACLE_ACTIVE"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Shooter env helper")
    parser.add_argument("command", choices=["build", "train", "eval"])
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.command == "build":
        cmd = ["bash", "build.sh", ENV_NAME, "--cpu"]
    elif args.command == "train":
        cmd = ["uv", "run", "puffer", "train", ENV_NAME, "--slowly"]
    else:
        cmd = ["uv", "run", "puffer", "eval", ENV_NAME, "--slowly"]

    subprocess.run(cmd + args.extra, check=True)


if __name__ == "__main__":
    main()
