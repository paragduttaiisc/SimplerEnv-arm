<div align="center">

# SimplerEnv on ARM

**Evaluate robot manipulation policies in [SimplerEnv](https://github.com/simpler-env/SimplerEnv), natively on ARM Linux.**

[![Platform](https://img.shields.io/badge/platform-Linux%20aarch64-0091BD?logo=arm&logoColor=white)](docs/ARM.md) [![Tested on](https://img.shields.io/badge/tested%20on-NVIDIA%20GB10-76B900?logo=nvidia&logoColor=white)](docs/ARM.md) [![SAPIEN](https://img.shields.io/badge/SAPIEN-2.2.2-orange)](https://github.com/haosulab/SAPIEN) [![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](arm/environment.yml) [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<table>
<tr>
<td width="25%"><img src="docs/images/rollout_stack_cube.gif" width="100%" alt="Robot rollout: stack the green block on the yellow block"></td>
<td width="25%"><img src="docs/images/rollout_eggplant_in_basket.gif" width="100%" alt="Robot rollout: put eggplant into yellow basket"></td>
<td width="25%"><img src="docs/images/rollout_carrot_on_plate.gif" width="100%" alt="Robot rollout: put carrot on plate"></td>
<td width="25%"><img src="docs/images/rollout_pick_coke_can.gif" width="100%" alt="Robot rollout: pick coke can"></td>
</tr>
<tr>
<td align="center" valign="top"><i>“stack the green block on the yellow block”</i></td>
<td align="center" valign="top"><i>“put eggplant into yellow basket”</i></td>
<td align="center" valign="top"><i>“put carrot on plate”</i></td>
<td align="center" valign="top"><i>“pick coke can”</i></td>
</tr>
</table>

<sub>Scripted rollouts, simulated and rendered on a GB10. Below each: the language instruction the task gives to a policy.</sub>

[Quick start](#quick-start) · [Tasks](#tasks) · [Match with x86](#match-with-x86) · [How it works](#how-it-works) · [Limits](#limits)

</div>

---

SimplerEnv needs SAPIEN 2.2, whose official wheels are x86-64 only. This fork builds **the same SAPIEN 2.2.2 from source** for aarch64 machines such as NVIDIA GB10, so the physics, the renderer and SimplerEnv's Python code stay the same.

- **14 tasks run headless**: WidowX and Google robot, including the ray-traced drawer scenes.
- **Checked against x86**: the same actions replayed on both machines, over 176 episodes.
- **One build script**: about 4 minutes on a GB10 with `JOBS=20`, with every dependency pinned.
- **Repeatable**: two separate installs gave bit-identical results.

## Quick start

**You need** an NVIDIA driver with Vulkan, the apt package `libvulkan1`, conda, and about 7 GB of disk. The drawer tasks also need a CUDA toolkit at `/usr/local/cuda` (or set `CUDA_PATH`).

```bash
git clone https://github.com/paragduttaiisc/SimplerEnv-arm && cd SimplerEnv-arm
git submodule update --init --depth 1

conda env create -n simpler-arm -f arm/environment.yml
conda activate simpler-arm

arm/build_sapien.sh        # builds SAPIEN 2.2.2 and its dependencies
uv pip install ~/simpler-arm-build/dist/sapien-2.2.2-*.whl -r arm/requirements.txt
uv pip install --no-deps --no-build-isolation -e . -e ManiSkill2_real2sim
```

Then run an episode:

```python
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

env = simpler_env.make("widowx_stack_cube")
obs, info = env.reset(seed=0, options={"obj_init_options": {"episode_id": 0}})
print(env.get_language_instruction())

done, truncated = False, False
while not (done or truncated):
    image = get_image_from_maniskill2_obs_dict(env, obs)  # uint8 RGB
    action = env.action_space.sample()  # your policy here: 3 position, 3 rotation, 1 gripper
    obs, reward, done, truncated, info = env.step(action)
print("success:", done)
```

> [!NOTE]
> Messages about `freedreno`, `/dev/dri/card0` or a missing `DISPLAY` are harmless. SAPIEN tries every Vulkan driver it finds before it uses the NVIDIA one.

> [!TIP]
> On x86-64, skip the build script and follow the [original guide](docs/SIMPLERENV.md#installation).

## Tasks

| Robot | Tasks tested on ARM | Rendering |
|---|---|---|
| WidowX | `widowx_carrot_on_plate` · `widowx_put_eggplant_in_basket` · `widowx_spoon_on_towel` · `widowx_stack_cube` | raster |
| Google robot | `google_robot_pick_{horizontal,vertical,standing}_coke_can` · `google_robot_pick_object` · `google_robot_move_near_{v0,v1}` | raster |
| Google robot | `google_robot_open_drawer` · `google_robot_close_drawer` · `google_robot_place_in_closed_drawer` · `google_robot_place_apple_in_closed_top_drawer` | ray traced |

Policies are not included. For RT-1 without TensorFlow, see [RT1-Pytorch](https://github.com/paragduttaiisc/RT1-Pytorch) (not yet tested with this ARM build).

## Match with x86

![First camera images of the four WidowX tasks: x86 in the top row, ARM in the bottom row](docs/images/arm_parity.jpg)

*First camera image of episode 0. Top: x86 (RTX 3070). Bottom: ARM (GB10).*

Contact physics is chaotic, so tiny rounding differences grow. The fair yardstick is therefore x86 against itself, with its inputs nudged by about 1 µm:

| Episodes with the same outcome as x86 | ARM | x86, nudged |
|---|---|---|
| WidowX (96 episodes) | **93** | 92 |
| Google robot (80 episodes) | **70** | 72 |

ARM differs from x86 about as much as x86 differs from its nudged self. Single episodes can still end differently, so **compare success rates, not episodes**. The full numbers are in [docs/ARM.md](docs/ARM.md#parity-with-x86-widowx).

Check your own machine:

```bash
python arm/parity.py actions --out actions.npz                    # once, on x86
python arm/parity.py record --actions actions.npz --out arm.npz   # on each machine
python arm/parity.py compare x86.npz arm.npz
```

## How it works

![SimplerEnv calls SAPIEN 2.2.2, which uses PhysX 4.1.1 through sse2neon, and the Vulkan renderer with the OptiX denoiser](docs/images/how_it_works.svg)

**Why not SAPIEN 3?** It has official ARM wheels ([3.0.3 on its GitHub releases page](https://github.com/haosulab/SAPIEN/releases/tag/3.0.3)), but it uses PhysX 5 and a different API. The original SimplerEnv would have to be ported to it, and scores would have to be validated again. Building 2.2.2 keeps results comparable with x86. If you prefer SAPIEN 3, ManiSkill3 has its own versions of the four WidowX tasks; they were not tested here.

<details>
<summary><b>What had to change, and why</b></summary>

<br>

| Change | Why |
|---|---|
| Pin PhysX **4.1.1** | The x86 wheel contains 4.1.1. With 4.1.2, the carrot drifted a median of 37 mm from x86 in an episode, instead of 1.7 mm |
| Compile PhysX's **x86 path** on ARM | On ARM, PhysX switches to other collision code and less exact division |
| Reproduce Intel's **reciprocal estimates** | `RCPPS` and `RSQRTPS` differ between CPU makers. The tables match an i7-11700K on all 2³² inputs |
| Turn off **fused multiply-add** | GCC and Eigen use it on ARM, but the x86 wheel does not |
| Leave out Kuafu, the gRPC render server and CoACD | No SimplerEnv task uses them |

All of it lives in [`arm/`](arm); details are in [docs/ARM.md](docs/ARM.md#changes-needed).

</details>

<details>
<summary><b>Repository layout</b></summary>

<br>

| Path | What it is |
|---|---|
| `arm/build_sapien.sh` | Builds SAPIEN and its dependencies |
| `arm/patches/`, `arm/sse/` | Source patches and the SSE emulation for PhysX |
| `arm/parity.py` | Compares two machines |
| `docs/ARM.md` | Port details and all measurements |
| `docs/SIMPLERENV.md` | The original SimplerEnv README: policies, metrics, adding environments |
| `simpler_env/`, `ManiSkill2_real2sim/` | SimplerEnv itself, unchanged |

</details>

## Limits

- No trained policy has been compared between ARM and x86 yet. Do that before you quote ARM scores.
- The parity check uses a simple script. It never grasps the spoon or opens a drawer, so those tasks are only weakly tested.
- Only NVIDIA GB10 has been tested (Ubuntu 24.04, driver 580, CUDA 13.0). Reports from other ARM machines are welcome.

## Credits

This work builds on [SimplerEnv](https://github.com/simpler-env/SimplerEnv) by Li et al. and on [allenzren's fork](https://github.com/allenzren/SimplerEnv), which adds the end-effector pose observation. It also uses [SAPIEN](https://github.com/haosulab/SAPIEN), [PhysX](https://github.com/NVIDIAGameWorks/PhysX) and [sse2neon](https://github.com/DLTcollab/sse2neon). It is not affiliated with any of them. The code is under the [MIT licence](LICENSE).

If you use the environments, please cite the SimplerEnv paper:

```bibtex
@article{li24simpler,
  title   = {Evaluating Real-World Robot Manipulation Policies in Simulation},
  author  = {Xuanlin Li and Kyle Hsu and Jiayuan Gu and Karl Pertsch and Oier Mees and Homer Rich Walke and Chuyuan Fu and Ishikaa Lunawat and Isabel Sieh and Sean Kirmani and Sergey Levine and Jiajun Wu and Chelsea Finn and Hao Su and Quan Vuong and Ted Xiao},
  journal = {arXiv preprint arXiv:2405.05941},
  year    = {2024}
}
```
