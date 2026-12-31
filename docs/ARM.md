# SimplerEnv on ARM Linux (aarch64)

The WidowX and Google robot tasks run headless on aarch64, tested on an NVIDIA GB10 (Ubuntu 24.04, driver 580, CUDA 13.0).
SAPIEN is the same version as on x86 (2.2.2), built from source. Results differ from x86 about as much as x86 differs from
itself when its inputs change by about a micrometre.

x86 is unchanged: SimplerEnv's Python code has no edits, and `pip install sapien==2.2.2` still applies there. The x86
reference numbers below come from this checkout.

## Install

You need an NVIDIA driver with Vulkan, the apt package `libvulkan1`, conda, and about 7 GB of disk. A CUDA toolkit at
`/usr/local/cuda` (or `CUDA_PATH`) is optional for WidowX but needed for the Google robot drawer tasks: they ray trace
with the OptiX denoiser, which needs CUDA's runtime library. With `nvcc` present, the stereo depth sensor is built
too. `nvcc` does not have to be on the `PATH`.

```bash
git clone https://github.com/paragduttaiisc/SimplerEnv-arm && cd SimplerEnv-arm
git submodule update --init --depth 1
conda env create -n simpler-arm -f arm/environment.yml
conda activate simpler-arm
arm/build_sapien.sh
uv pip install ~/simpler-arm-build/dist/sapien-2.2.2-*.whl -r arm/requirements.txt
uv pip install --no-deps --no-build-isolation -e . -e ManiSkill2_real2sim
```

`arm/build_sapien.sh` takes about 4 minutes on GB10 with `JOBS=20` (the default is 12). Sources and logs go to
`~/simpler-arm-build`; set `SAPIEN_ARM_WORK` to change that. The wheel loads libraries from the conda env it was built in,
so build it once per env.

Messages about `freedreno`, `/dev/dri/card0` or a missing `DISPLAY` are harmless: SAPIEN tries every Vulkan driver
installed and then uses the NVIDIA one.

## Route chosen

| Route | aarch64 support | Effect on results | Decision |
|---|---|---|---|
| Build SAPIEN 2.2.2 from source | Everything needed has public source, including PhysX 4.1.1 and the Vulkan renderer | Same physics and renderer code as x86 | **Chosen** |
| Move to SAPIEN 3 / ManiSkill3 | Official aarch64 wheels for SAPIEN 3.0.3 on its GitHub releases page (not on PyPI). ManiSkill3 has these four tasks | PhysX 5 and a changed renderer, so scores must be validated again | Fallback |
| Rebuild the scenes in Isaac Sim | Runs on GB10 | Different physics, renderer and assets, so scores are not comparable with published SimplerEnv numbers | Last resort |

Evidence for the first route:

- Every SAPIEN 2.2.x wheel on PyPI is x86_64 only, but the source is public. The headers, shaders and Python files in the
  2.2.2 wheel match git tag `2.2.1`. There is no `2.2.2` tag.
- `sapien-vulkan-2` (the renderer) is public at the pinned commit, and its headers match the wheel.
- SAPIEN's own C++ has no x86 intrinsics.

## Changes needed

All changes are in `arm/`; SimplerEnv and ManiSkill2_real2sim are not modified.

1. **PhysX 4.1.1, not the head of the 4.1 branch.** The wheel's headers match commit `ae80dede` (4.1.1). The branch head is
   4.1.2, which changed the articulation and solver code. This mattered most: with 4.1.2 the carrot drifted a median of
   37 mm from x86 during an episode; with 4.1.1, 1.7 mm.
2. **PhysX's x86 code path on ARM.** On ARM, PhysX turns off its BV4 mesh collision, SIMD box tests and SIMD broadphase, and
   divides by Newton iteration. The patch makes it take the x86-64 path, with SSE2 emulated by
   [sse2neon](https://github.com/DLTcollab/sse2neon). Its effect was not measured separately with 4.1.1; with 4.1.2 it was small.
3. **Intel's reciprocal estimates.** PhysX uses `RCPPS` and `RSQRTPS`, whose exact values are chosen by the CPU vendor.
   `arm/sse/` reproduces an Intel i7-11700K from tables. `check_estimates.c` found no mismatch over all 2^32 inputs. AMD CPUs
   may use other tables, so x86 machines can differ from each other too.
4. **No fused multiply-add** (`-ffp-contract=off -U__ARM_FEATURE_FMA`). SAPIEN's CMake files overwrite `CXXFLAGS`, so a patch
   passes the flags through `SAPIEN_CXX_FLAGS`.
5. **Parts left out:** Kuafu, the gRPC render server and CoACD. No SimplerEnv task uses them. Without a CUDA toolkit, the
   OptiX denoiser and the stereo depth sensor are left out too; the renderer needed small fixes to compile that way.
6. **Stereo depth.** ManiSkill2 imports `StereoDepthSensor` even when no task uses it. Its CUDA code is now compiled for the
   GPU of the build machine, because CUDA 13 no longer supports some of the listed GPU generations. In a build without
   `nvcc` the import works, but using the class raises an error. On a test scene its depth map matched x86 (median
   difference 0, 99th percentile 4 mm).
7. **Packaging:** `libsapien.so` ships inside the wheel, and one PhysX 4.1.1 `const` error that GCC rejects is fixed.

## Parity with x86: WidowX

`arm/parity.py` replays the same actions, open loop, for all 24 layouts of each task. The actions come from a scripted
pick-and-place run once on x86. x86 is an i7-11700K with an RTX 3070. Each machine repeats its own runs bit for bit
(checked on 12 episodes), and two separate installs on GB10 agree bit for bit on all 96.

Contact is chaotic, so tiny differences grow. The "x86, 1 µm" rows are the yardstick: x86 against itself, with up to 1 µm
added to the objects' start positions and 1e-6 to the actions.

Distances are for the object to be moved; "largest" is over the whole episode.

| Task | Compared with x86 | After reset, median / worst | Largest, median | End-effector largest, median | Same outcome |
|---|---|---|---|---|---|
| carrot on plate | ARM | 0.0009 / 0.002 mm | 1.7 mm | 0.38 mm | 24/24 |
| | x86, 1 µm | 0.0023 / 0.010 mm | 1.4 mm | 0.41 mm | 24/24 |
| eggplant in basket | ARM | 0.0062 / 2.98 mm | 23.8 mm | 0.09 mm | 22/24 |
| | x86, 1 µm | 0.0196 / 0.61 mm | 22.9 mm | 0.11 mm | 22/24 |
| spoon on towel | ARM | 0.0032 / 0.014 mm | 1.6 mm | 1.14 mm | 23/24 |
| | x86, 1 µm | 0.0048 / 0.015 mm | 4.5 mm | 1.05 mm | 22/24 |
| stack cube | ARM | 0.0000 / 0.000 mm | 0.6 mm | 0.01 mm | 24/24 |
| | x86, 1 µm | 0.0010 / 0.002 mm | 0.6 mm | 0.02 mm | 24/24 |

"Same outcome" means that grasped, success at any step and success at the last step all agree.

Episodes with success at any step, x86 / ARM: carrot 12/12, eggplant 22/24, spoon 1/0, cube 24/24.

First camera image after reset, worst of 24 episodes:

| Task | Mean difference (0-255) | Pixels off by more than 8 | PSNR |
|---|---|---|---|
| carrot on plate | 0.0005 | 0.0007% | 68.0 dB |
| eggplant in basket | 0.2491 | 0.2803% | 34.2 dB |
| spoon on towel | 0.0046 | 0.0059% | 54.3 dB |
| stack cube | 0 | 0 | identical in all 24 |

![First images for episode 0: x86 above, ARM below](images/arm_parity.jpg)

What this means:

- **ARM is not bit-identical to x86.** The end-effector pose after reset is, and so are the cube scenes. The rest differ from
  the first contact on.
- **Single episodes can end differently** (3 of 96 here). Compare success rates, not episodes.
- **Eggplant differs most at reset**, because it is dropped into the sink and rolls. It starts up to 3 mm and
  10° away from x86.
- **The scripted actions never grasp the spoon**, so that task is a weak test of grasping.
- **No policy has been run on ARM yet.** Before quoting ARM scores, run one policy on both machines and compare its rates.

A control step takes about 48 ms on GB10 and 61 ms on the x86 PC, with four tasks running at once on each.

## Parity with x86: Google robot

Same method, with 8 episodes per task (80 in total). The scripted actions reach for the object, or push and pull at the
drawer front. The control adds 1e-6 to the actions and 1 µm to the height objects are dropped from.

| Task | Object after reset, worst: ARM / control | Same outcome: ARM / control | Success at any step: x86 / ARM / control |
|---|---|---|---|
| pick horizontal coke can | 0.03 / 0.05 mm | 5 / 6 of 8 | 4 / 3 / 4 |
| pick vertical coke can | 0.05 / 0.05 mm | 7 / 7 of 8 | 2 / 1 / 2 |
| pick standing coke can | 0.01 / 0.02 mm | 8 / 8 of 8 | 7 / 7 / 7 |
| pick object | 0.00 / 4.37 mm | 7 / 8 of 8 | 3 / 3 / 3 |
| move near v0 | 1.55 / 0.93 mm | 6 / 6 of 8 | 4 / 3 / 3 |
| move near v1 | 1.55 / 0.93 mm | 6 / 6 of 8 | 4 / 3 / 3 |
| open drawer | 0 / 0 mm (drawer) | 8 / 8 of 8 | 0 / 0 / 0 |
| close drawer | 0 / 0 mm (drawer) | 7 / 7 of 8 | 2 / 1 / 1 |
| place in closed drawer | 0.03 / 0.85 mm | 8 / 8 of 8 | 0 / 0 / 0 |
| place apple in closed top drawer | 0.09 / 0.05 mm | 8 / 8 of 8 | 0 / 0 / 0 |

In total 70 of 80 episodes have the same outcome on ARM, and 72 of 80 in the control.

- **First images:** 51 to 60 dB PSNR in the worst episode, and 33 dB for move near, where an object settles up to 1.5 mm
  away (the control gives 32 dB there). In the ray-traced drawer tasks the mean difference is at most 0.17 levels.
- **Weak spots of this check:** the script never opens a drawer or places an object in one, so those outcomes agree because
  every episode fails. With 8 episodes per task, small differences in success rate would not show.
- **Speed:** 79 to 86 ms per step for the table tasks and 127 to 185 ms with ray tracing on GB10 (five tasks at once),
  against 104 to 114 ms and 233 to 246 ms on x86 (four at once).

## Repeating the check

```bash
python arm/parity.py actions --out actions.npz                       # once, on x86; add "--set google --episodes 0 1 2 3 4 5 6 7"
python arm/parity.py record --actions actions.npz --out x86.npz      # on each machine
python arm/parity.py compare x86.npz arm.npz                         # --verbose lists every episode
```

## Not covered

- **Policies.** Only scripted actions were compared, not success rates of a trained policy.
- **Tasks not run separately:** the top, middle and bottom variants of the drawer tasks, and the general coke can task. They
  use the same scenes as the tasks above.
- **Other ARM machines.** Only GB10 was tested.
