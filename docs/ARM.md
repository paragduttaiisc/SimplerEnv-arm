# SimplerEnv on ARM Linux (aarch64)

The four WidowX tasks run headless on aarch64, tested on an NVIDIA GB10 (Ubuntu 24.04, driver 580). SAPIEN is the same
version as on x86 (2.2.2), built from source. Over 96 episodes the results differ from x86 about as much as x86 differs
from itself when the objects start 1 µm away. The Google robot tasks are untested.

x86 is unchanged: SimplerEnv's Python code has no edits, and `pip install sapien==2.2.2` still applies there. The x86
reference numbers below come from this checkout.

## Install

You need an NVIDIA driver with Vulkan, the apt package `libvulkan1`, conda, and about 7 GB of disk.

```bash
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
5. **Parts left out:** CUDA interop, the OptiX denoiser, Kuafu, the gRPC render server and CoACD. The WidowX tasks use none
   of them. The renderer needed small fixes to compile without CUDA.
6. **Stereo depth placeholder.** ManiSkill2 imports `StereoDepthSensor`, which needs CUDA. The import works; using the class
   raises an error.
7. **Packaging:** `libsapien.so` ships inside the wheel, and one PhysX 4.1.1 `const` error that GCC rejects is fixed.

## Parity with x86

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

To repeat the check:

```bash
python arm/parity.py actions --out actions.npz                       # once, on x86
python arm/parity.py record --actions actions.npz --out x86.npz      # on each machine
python arm/parity.py compare x86.npz arm.npz                         # --verbose lists every episode
```

## Not covered

- **Google robot tasks.** The drawer tasks ray trace with the OptiX denoiser, which this build leaves out, so their images
  would be noisier than on x86. That needs a build with CUDA.
- **Other ARM machines.** Only GB10 was tested.
