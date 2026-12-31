"""Check that two machines simulate SimplerEnv's tasks the same way.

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

WIDOWX = ["widowx_carrot_on_plate", "widowx_put_eggplant_in_basket", "widowx_spoon_on_towel", "widowx_stack_cube"]
GOOGLE = [
    "google_robot_pick_horizontal_coke_can",
    "google_robot_pick_vertical_coke_can",
    "google_robot_pick_standing_coke_can",
    "google_robot_pick_object",
    "google_robot_move_near_v0",
    "google_robot_move_near_v1",
    "google_robot_open_drawer",
    "google_robot_close_drawer",
    "google_robot_place_in_closed_drawer",
    "google_robot_place_apple_in_closed_top_drawer",
]
SETS = {"widowx": WIDOWX, "google": GOOGLE}
POSES = ("ee", "source", "target", "drawer")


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


def bodies(raw: Any) -> dict[str, Any]:
    """The objects that matter in this task: what to move, where to, and the drawer."""
    names = {"source": ("episode_source_obj", "obj"), "target": ("episode_target_obj",), "drawer": ("drawer_obj",)}
    found = {
        k: next((getattr(raw, a) for a in attrs if getattr(raw, a, None) is not None), None)
        for k, attrs in names.items()
    }
    return {k: v for k, v in found.items() if v is not None}


def state(env: Any) -> dict[str, np.ndarray]:
    raw = env.unwrapped
    out = {k: pose(body.pose) for k, body in bodies(raw).items()}
    return out | {"ee": pose(raw.agent.ee_pose), "qpos": np.asarray(raw.agent.robot.get_qpos(), dtype=np.float64)}


def scripted_plan(raw: Any, is_google: bool) -> list[tuple[np.ndarray, float, int]]:
    """Waypoints as (goal xyz in the world, gripper command, steps)."""
    # WidowX commands the finger position (1 = open); the Google robot commands a change (1 = close further).
    opened, closed = (-1.0, 1.0) if is_google else (1.0, -1.0)
    found = bodies(raw)
    if "source" not in found:  # drawer tasks: push against the drawer front, close the gripper and pull back
        front = found["drawer"].pose.transform(found["drawer"].cmass_local_pose).p
        far, near = front + [0.35, 0, 0], front + [0.12, 0, 0]
        return [(far, opened, 14), (near, opened, 14), (near, closed, 4), (far, closed, 14)]
    grasp = found["source"].pose.p
    goal = found.get("target", found.get("drawer"))
    place = grasp + [0.1, 0.1, 0] if goal is None else goal.pose.p
    over = np.array([place[0], place[1], grasp[2] + 0.12])
    return [
        (grasp + [0, 0, 0.08], opened, 9),
        (grasp + [0, 0, 0.005], opened, 7),
        (grasp + [0, 0, 0.005], closed, 4),
        (grasp + [0, 0, 0.12], closed, 7),
        (over, closed, 12),
        (over - [0, 0, 0.07], closed, 5),
        (over - [0, 0, 0.07], opened, 4),
        (over, opened, 4),
    ]


def scripted_actions(env: Any, episode: int, is_google: bool) -> np.ndarray:
    """Actions of a simple controller that sees the simulator state."""
    reset(env, episode)
    raw = env.unwrapped
    base = raw.agent.robot.pose.inv()
    limit = 0.06 if is_google else 0.03
    actions = []
    for goal, gripper, steps in scripted_plan(raw, is_google):
        for _ in range(steps):
            here = base.transform(raw.agent.ee_pose).p
            there = base.to_transformation_matrix() @ np.append(goal, 1.0)
            delta = np.clip((there[:3] - here) * 0.7, -limit, limit)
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
        grasped.append(bool(info.get("is_src_obj_grasped", info.get("is_grasped", False))))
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
    groups = {t: [k for k in keys if k.startswith(t + "/")] for t in WIDOWX + GOOGLE}
    if verbose:
        groups |= {k: [k] for k in keys}
    groups = {name: ks for name, ks in groups.items() if ks}
    shown = [p for p in POSES if any(f"{k}/{p}" in a.files for k in keys)]

    print("\nFirst image after reset, 0-255 levels (worst episode)")
    print(f"{'':46s} {'mean diff':>9s} {'pixels >8':>9s} {'max':>4s} {'PSNR dB':>8s}")
    for name, ks in groups.items():
        rows = []
        for k in ks:
            diff = np.abs(a[f"{k}/images"][0].astype(np.float64) - b[f"{k}/images"][0].astype(np.float64))
            mse = np.mean(diff**2)
            rows.append(
                (diff.mean(), np.mean(diff.max(-1) > 8), diff.max(), 10 * np.log10(255**2 / mse) if mse else np.inf)
            )
        r = np.array(rows)
        print(f"{name:46s} {r[:, 0].max():9.4f} {r[:, 1].max():9.4%} {r[:, 2].max():4.0f} {r[:, 3].min():8.1f}")

    for label, pick in (("after reset", lambda v: v[0]), ("largest over the episode", np.max)):
        print(f"\nPose difference {label}: median / worst episode")
        print(f"{'':46s} " + " ".join(f"{p + ' mm':>19s} {p + ' deg':>17s}" for p in shown))
        for name, ks in groups.items():
            cells = []
            for p in shown:
                if f"{ks[0]}/{p}" not in a.files:
                    cells.append(f"{'-':>37s}")
                    continue
                mm, deg = np.array([[pick(v) for v in distances(a, b, k, p)] for k in ks]).T
                cells.append(f"{np.median(mm):8.4f} / {mm.max():8.4f} {np.median(deg):7.3f} / {deg.max():7.3f}")
            print(f"{name:46s} " + " ".join(cells))

    print("\nOutcomes A/B, number of episodes; 'same' = episodes where all three agree; median step time in ms")
    print(f"{'':46s} {'grasped':>9s} {'success':>9s} {'at end':>9s} {'same':>9s} {'step':>9s}")
    for name, ks in groups.items():
        x, y = (np.array([outcome(d, k) for k in ks]) for d in (a, b))
        ms = [1000 * np.median(np.concatenate([d[f"{k}/seconds"] for k in ks])) for d in (a, b)]
        cells = [f"{x[:, i].sum()}/{y[:, i].sum()}" for i in range(3)] + [
            f"{(x == y).all(1).sum()}/{len(ks)}",
            f"{ms[0]:.0f}/{ms[1]:.0f}",
        ]
        print(f"{name:46s} " + " ".join(f"{c:>9s}" for c in cells))


def run_task(
    task: str, episodes: list[int], plans: dict[str, np.ndarray] | None, perturb: float
) -> dict[str, np.ndarray]:
    env = make(task)
    out: dict[str, np.ndarray] = {}
    if plans is None:
        for episode in episodes:
            out[f"{task}/{episode:02d}"] = scripted_actions(env, episode, task in GOOGLE)
    else:
        rng = np.random.default_rng(0)
        if task in WIDOWX:
            layouts = env.unwrapped._xy_configs
            layouts[:] = [xy + rng.uniform(-perturb, perturb, np.shape(xy)) for xy in layouts]
        elif perturb:
            env.unwrapped.scene_table_height += perturb  # objects are dropped from a height relative to this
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
    q.add_argument("--set", choices=SETS, default="widowx", help="which tasks")
    q.add_argument("--tasks", nargs="+", default=[], help="these tasks instead of a whole set")
    q.add_argument("--episodes", type=int, nargs="+", default=list(range(24)), help="WidowX has 24 distinct layouts")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--workers", type=int, default=4, help="simulator processes at a time")
    q = sub.add_parser("record")
    q.add_argument("--actions", type=Path, required=True)
    q.add_argument(
        "--perturb",
        type=float,
        default=0.0,
        help="size of the noise on arm actions, WidowX object positions and Google drop heights",
    )
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--workers", type=int, default=4, help="simulator processes at a time")
    q = sub.add_parser("compare")
    q.add_argument("files", type=Path, nargs=2)
    q.add_argument("--verbose", action="store_true", help="also list every episode")
    args = p.parse_args()

    if args.mode == "compare":
        a, b = (np.load(f) for f in args.files)
        compare(a, b, args.verbose)
        return
    out: dict[str, Any] = {"host": f"{platform.node()} {platform.machine()}"}
    if args.mode == "actions":
        jobs = [(t, args.episodes, None, 0.0) for t in args.tasks or SETS[args.set]]
    else:
        plans = dict(np.load(args.actions))
        jobs = [(t, [], plans, args.perturb) for t in sorted({k.split("/")[0] for k in plans if "/" in k})]
    # one process per task: SAPIEN keeps its first renderer settings for the life of the process
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        for result in pool.map(run_task, *zip(*jobs, strict=True)):
            out |= result
    np.savez_compressed(args.out, **out)


if __name__ == "__main__":
    main()
