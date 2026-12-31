"""Check that two machines simulate SimplerEnv's WidowX tasks the same way.

    python arm/parity.py actions --out actions.npz                       # once, on the reference machine
    python arm/parity.py record --actions actions.npz --out x86.npz      # on each machine
    python arm/parity.py compare x86.npz arm.npz

`actions` runs a scripted pick-and-place that sees the simulator state, and saves the actions it took. `record` replays
those actions open loop, so every machine gets the same numbers and any difference comes from physics or rendering.
Recording twice on one machine and comparing the two files gives the noise floor. `record --perturb 1e-6` adds noise of
that size to the objects' start positions (metres) and to the actions: contact is chaotic, so this shows how far two
runs drift apart from tiny changes.
Each task runs in its own process.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

TASKS = ["widowx_carrot_on_plate", "widowx_put_eggplant_in_basket", "widowx_spoon_on_towel", "widowx_stack_cube"]
POSES = ("ee", "source", "target")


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
    grasp = raw.episode_source_obj.pose.p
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
    first, states, success, grasped, seconds = image(env, obs), [state(env)], [], [], []
    for action in actions:
        start = time.perf_counter()
        _, _, done, _, info = env.step(action)
        seconds.append(time.perf_counter() - start)
        states.append(state(env))
        success.append(bool(done))
        grasped.append(bool(info["is_src_obj_grasped"]))
    out = {k: np.stack([s[k] for s in states]) for k in states[0]}
    return out | {
        "images": first[None],
        "success": np.array(success),
        "grasped": np.array(grasped),
        "seconds": np.array(seconds),
    }


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(a * b, axis=-1)) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))


def outcome(d: Any, key: str) -> tuple[bool, bool, bool]:
    success = d[f"{key}/success"]
    return bool(d[f"{key}/grasped"].any()), bool(success.any()), bool(success[-1])


def distances(a: Any, b: Any, key: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-step distance (mm) and angle (deg) between the two recordings of one pose."""
    x, y = a[f"{key}/{name}"], b[f"{key}/{name}"]
    return 1000 * np.linalg.norm(x[:, :3] - y[:, :3], axis=1), angle_deg(x[:, 3:], y[:, 3:])


def compare(a: Any, b: Any, verbose: bool) -> None:
    print(f"A: {a['host']}   B: {b['host']}")
    keys = sorted(
        {k.rsplit("/", 1)[0] for k in a.files if k.endswith("/ee")}
        & {k.rsplit("/", 1)[0] for k in b.files if k.endswith("/ee")}
    )
    groups = {t: [k for k in keys if k.startswith(t + "/")] for t in TASKS}
    if verbose:
        groups |= {k: [k] for k in keys}
    groups = {name: ks for name, ks in groups.items() if ks}

    print("\nFirst image after reset, 0-255 levels (worst episode)")
    print(f"{'':34s} {'mean diff':>9s} {'pixels >8':>9s} {'max':>4s} {'PSNR dB':>8s}")
    for name, ks in groups.items():
        rows = []
        for k in ks:
            diff = np.abs(a[f"{k}/images"][0].astype(np.float64) - b[f"{k}/images"][0].astype(np.float64))
            mse = np.mean(diff**2)
            rows.append(
                (diff.mean(), np.mean(diff.max(-1) > 8), diff.max(), 10 * np.log10(255**2 / mse) if mse else np.inf)
            )
        r = np.array(rows)
        print(f"{name:34s} {r[:, 0].max():9.4f} {r[:, 1].max():9.4%} {r[:, 2].max():4.0f} {r[:, 3].min():8.1f}")

    for label, pick in (("after reset", lambda v: v[0]), ("largest over the episode", np.max)):
        print(f"\nPose difference {label}: median / worst episode")
        print(f"{'':34s} " + " ".join(f"{p + ' mm':>19s} {p + ' deg':>17s}" for p in POSES))
        for name, ks in groups.items():
            cells = []
            for p in POSES:
                mm, deg = np.array([[pick(v) for v in distances(a, b, k, p)] for k in ks]).T
                cells.append(f"{np.median(mm):8.4f} / {mm.max():8.4f} {np.median(deg):7.3f} / {deg.max():7.3f}")
            print(f"{name:34s} " + " ".join(cells))

    print("\nOutcomes A/B, number of episodes; 'same' = episodes where all three agree; median step time in ms")
    print(f"{'':34s} {'grasped':>9s} {'success':>9s} {'at end':>9s} {'same':>9s} {'step':>9s}")
    for name, ks in groups.items():
        x, y = (np.array([outcome(d, k) for k in ks]) for d in (a, b))
        ms = [1000 * np.median(np.concatenate([d[f"{k}/seconds"] for k in ks])) for d in (a, b)]
        cells = [f"{x[:, i].sum()}/{y[:, i].sum()}" for i in range(3)] + [
            f"{(x == y).all(1).sum()}/{len(ks)}",
            f"{ms[0]:.0f}/{ms[1]:.0f}",
        ]
        print(f"{name:34s} " + " ".join(f"{c:>9s}" for c in cells))


def run_task(
    task: str, episodes: list[int], plans: dict[str, np.ndarray] | None, perturb: float
) -> dict[str, np.ndarray]:
    env = make(task)
    out: dict[str, np.ndarray] = {}
    if plans is None:
        for episode in episodes:
            out[f"{task}/{episode:02d}"] = scripted_actions(env, episode)
    else:
        rng = np.random.default_rng(0)
        layouts = env.unwrapped._xy_configs
        layouts[:] = [xy + rng.uniform(-perturb, perturb, np.shape(xy)) for xy in layouts]
        for key in sorted(k for k in plans if k.startswith(task + "/")):
            actions = plans[key].copy()
            actions[:, :6] += rng.uniform(-perturb, perturb, actions[:, :6].shape)
            rec = record(env, int(key.split("/")[1]), actions)
            out |= {f"{key}/{k}": v for k, v in rec.items()}
    env.close()
    print(f"{task}: done", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("actions")
    q.add_argument("--episodes", type=int, nargs="+", default=list(range(24)), help="24 = every distinct layout")
    q.add_argument("--tasks", nargs="+", default=TASKS)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("record")
    q.add_argument("--actions", type=Path, required=True)
    q.add_argument(
        "--perturb", type=float, default=0.0, help="half-width of the uniform noise on object positions and arm actions"
    )
    q.add_argument("--tasks", nargs="+", default=TASKS)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("compare")
    q.add_argument("files", type=Path, nargs=2)
    q.add_argument("--verbose", action="store_true", help="also list every episode")
    args = p.parse_args()

    if args.mode == "compare":
        a, b = (np.load(f) for f in args.files)
        compare(a, b, args.verbose)
        return
    plans = None if args.mode == "actions" else dict(np.load(args.actions))
    out: dict[str, Any] = {"host": f"{platform.node()} {platform.machine()}"}
    with ProcessPoolExecutor(len(args.tasks), mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(run_task, t, getattr(args, "episodes", []), plans, getattr(args, "perturb", 0.0))
            for t in args.tasks
        ]
        for job in jobs:
            out |= job.result()
    np.savez_compressed(args.out, **out)


if __name__ == "__main__":
    main()
