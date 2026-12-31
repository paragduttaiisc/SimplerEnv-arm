"""Check that two machines simulate SimplerEnv's WidowX tasks the same way.

    python arm/parity.py actions --out actions.npz                       # once, on the reference machine
    python arm/parity.py record --actions actions.npz --out x86.npz      # on each machine
    python arm/parity.py compare x86.npz arm.npz

`actions` runs a scripted pick-and-place that sees the simulator state, and saves the actions it took. `record` replays
those actions open loop, so every machine gets the same numbers and any difference comes from physics or rendering.
Recording twice on one machine and comparing the two files gives the noise floor.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

TASKS = ["widowx_carrot_on_plate", "widowx_put_eggplant_in_basket", "widowx_spoon_on_towel", "widowx_stack_cube"]
POSES = ("ee", "source", "target")
IMAGE_EVERY = 10


def pose(p: Any) -> np.ndarray:
    return np.concatenate([p.p, p.q]).astype(np.float64)


def make(task: str) -> Any:
    os.environ.setdefault("SAPIEN_HEADLESS", "1")
    import simpler_env

    return simpler_env.make(task)


def reset(env: Any, episode: int) -> dict[str, Any]:
    return env.reset(seed=episode, options={"obj_init_options": {"episode_id": episode}})[0]


def image(env: Any, obs: dict[str, Any]) -> np.ndarray:
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    return np.asarray(get_image_from_maniskill2_obs_dict(env, obs))


def state(env: Any) -> dict[str, np.ndarray]:
    raw = env.unwrapped
    return {
        "ee": pose(raw.agent.ee_pose),
        "source": pose(raw.episode_source_obj.pose),
        "target": pose(raw.episode_target_obj.pose),
        "qpos": np.asarray(raw.agent.robot.get_qpos(), dtype=np.float64),
    }


def scripted_actions(env: Any, episode: int) -> np.ndarray:
    """Reach above the source object, grasp, lift, move above the target and release."""
    reset(env, episode)
    raw = env.unwrapped
    grasp = raw.episode_source_obj.pose.p + np.array([0, 0, 0.0])
    place = raw.episode_target_obj.pose.p
    base = raw.agent.robot.pose.inv()
    # (goal xyz in the world, gripper command, steps)
    plan = [
        (grasp + [0, 0, 0.08], 1.0, 9),
        (grasp + [0, 0, 0.005], 1.0, 7),
        (grasp + [0, 0, 0.005], -1.0, 4),
        (grasp + [0, 0, 0.12], -1.0, 7),
        (np.array([place[0], place[1], grasp[2] + 0.12]), -1.0, 12),
        (np.array([place[0], place[1], grasp[2] + 0.05]), -1.0, 5),
        (np.array([place[0], place[1], grasp[2] + 0.05]), 1.0, 4),
        (np.array([place[0], place[1], grasp[2] + 0.12]), 1.0, 4),
    ]
    actions = []
    for goal, gripper, steps in plan:
        for _ in range(steps):
            here = base.transform(raw.agent.ee_pose).p
            there = base.to_transformation_matrix() @ np.append(goal, 1.0)
            delta = np.clip((there[:3] - here) * 0.7, -0.03, 0.03)
            action = np.concatenate([delta, np.zeros(3), [gripper]]).astype(np.float32)
            env.step(action)
            actions.append(action)
    return np.stack(actions)


def record(env: Any, episode: int, actions: np.ndarray) -> dict[str, np.ndarray]:
    obs = reset(env, episode)
    images, states, success, grasped, seconds = [image(env, obs)], [state(env)], [], [], []
    for i, action in enumerate(actions, start=1):
        start = time.perf_counter()
        obs, _, done, _, info = env.step(action)
        seconds.append(time.perf_counter() - start)
        states.append(state(env))
        success.append(bool(done))
        grasped.append(bool(info["is_src_obj_grasped"]))
        if i % IMAGE_EVERY == 0:
            images.append(image(env, obs))
    out = {k: np.stack([s[k] for s in states]) for k in states[0]}
    return out | {
        "images": np.stack(images),
        "success": np.array(success),
        "grasped": np.array(grasped),
        "seconds": np.array(seconds),
    }


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(a * b, axis=-1)) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))


def compare(a: Any, b: Any) -> None:
    print(f"A: {a['host']}   B: {b['host']}")
    keys = sorted({k.rsplit("/", 1)[0] for k in a.files if "/" in k} & {k.rsplit("/", 1)[0] for k in b.files if "/" in k})
    print("\nFirst image, 0-255 levels (after reset):")
    print(f"{'task/episode':36s} {'mean':>7s} {'p99':>5s} {'max':>4s} {'>8':>8s} {'PSNR dB':>8s}")
    for key in keys:
        x, y = (d[f"{key}/images"][0].astype(np.float64) for d in (a, b))
        diff = np.abs(x - y)
        mse = np.mean((x - y) ** 2)
        psnr = 10 * np.log10(255**2 / mse) if mse else np.inf
        row = f"{diff.mean():7.4f} {np.percentile(diff, 99):5.1f} {diff.max():4.0f} {np.mean(diff.max(-1) > 8):8.3%} {psnr:8.1f}"
        print(f"{key:36s} {row}")
    for label, pick in (("after reset", lambda v: v[:1]), ("largest over the episode", lambda v: v), ("last step", lambda v: v[-1:])):
        print(f"\nPose difference, {label} (mm / deg):")
        print(f"{'task/episode':36s} " + " ".join(f"{p:>17s}" for p in POSES))
        for key in keys:
            cells = []
            for p in POSES:
                x, y = pick(a[f"{key}/{p}"]), pick(b[f"{key}/{p}"])
                mm = 1000 * np.linalg.norm(x[:, :3] - y[:, :3], axis=1).max()
                cells.append(f"{mm:9.4f} / {angle_deg(x[:, 3:], y[:, 3:]).max():5.2f}")
            print(f"{key:36s} " + " ".join(f"{c:>17s}" for c in cells))
    print("\nOutcome (A/B): grasped at any step, success at any step, success at the last step; median step time in ms")
    same = 0
    for key in keys:
        flags = []
        for d in (a, b):
            g, s = d[f"{key}/grasped"], d[f"{key}/success"]
            flags.append((bool(g.any()), bool(s.any()), bool(s[-1])))
        same += flags[0] == flags[1]
        ms = [1000 * np.median(d[f"{key}/seconds"]) for d in (a, b)]
        cells = "  ".join(f"{int(p)}/{int(q)}" for p, q in zip(*flags))
        print(f"{key:36s} {cells}   {ms[0]:.0f}/{ms[1]:.0f}")
    print(f"\nSame outcome in {same}/{len(keys)} episodes")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("actions")
    q.add_argument("--episodes", type=int, nargs="+", default=[0, 5, 11])
    q.add_argument("--tasks", nargs="+", default=TASKS)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("record")
    q.add_argument("--actions", type=Path, required=True)
    q.add_argument("--tasks", nargs="+", default=TASKS)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("compare")
    q.add_argument("files", type=Path, nargs=2)
    args = p.parse_args()

    if args.mode == "compare":
        a, b = (np.load(f) for f in args.files)
        compare(a, b)
        return
    out: dict[str, Any] = {"host": f"{platform.node()} {platform.machine()}"}
    plans = None if args.mode == "actions" else np.load(args.actions)
    for task in args.tasks:
        env = make(task)
        if plans is None:
            for episode in args.episodes:
                out[f"{task}/{episode:02d}"] = scripted_actions(env, episode)
        else:
            for key in sorted(k for k in plans.files if k.startswith(task + "/")):
                rec = record(env, int(key.split("/")[1]), plans[key])
                out |= {f"{key}/{k}": v for k, v in rec.items()}
                print(f"{key}: grasped={rec['grasped'].any()} success={rec['success'].any()}", flush=True)
        env.close()
    np.savez_compressed(args.out, **out)


if __name__ == "__main__":
    main()
