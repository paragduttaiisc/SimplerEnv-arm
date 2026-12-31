#!/usr/bin/env bash
# Build SAPIEN 2.2.2 (git tag 2.2.1, the source of the 2.2.2 wheels) as a wheel for aarch64 Linux.
#
#   conda activate <env created by the steps in docs/ARM.md>
#   arm/build_sapien.sh            # every stage
#   arm/build_sapien.sh sapien     # one stage: deps1 | deps2 | sapien
#
# Every dependency is pinned to the version in SAPIEN's own docker/Dockerfile and is installed into the
# active conda env. The wheel links against that env, so it is not portable to other machines.
# With a CUDA toolkit at CUDA_PATH (default /usr/local/cuda), the OptiX denoiser and the stereo depth sensor are
# built too; the Google robot drawer tasks need the denoiser. Left out: Kuafu, the gRPC render server and CoACD.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CONDA_PREFIX:?activate the conda env first}"
WORK=${SAPIEN_ARM_WORK:-$HOME/simpler-arm-build}
JOBS=${JOBS:-12}
STAGE=${1:-all}
VULKAN_LIB=${VULKAN_LIB:-/usr/lib/aarch64-linux-gnu/libvulkan.so.1}
SRC=$WORK/src LOG=$WORK/log
mkdir -p "$SRC" "$LOG"

[ "$(uname -m)" = aarch64 ] || { echo "This script is for aarch64; on x86_64 use 'pip install sapien==2.2.2'." >&2; exit 1; }
[ -e "$VULKAN_LIB" ] || { echo "Vulkan loader not found at $VULKAN_LIB (apt package libvulkan1)." >&2; exit 1; }

# GCC fuses a*b+c on aarch64 by default, and Eigen does it by hand. x86-64 builds do not, so switch both off to stay close
# to the x86 wheel.
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_ARGS
export CFLAGS="-fPIC -ffp-contract=off -U__ARM_FEATURE_FMA"
export CXXFLAGS="$CFLAGS -isystem $CONDA_PREFIX/include -isystem $CONDA_PREFIX/include/eigen3"
export LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib -Wl,-rpath-link,$CONDA_PREFIX/lib"
export VULKAN_SDK=$CONDA_PREFIX CMAKE_PREFIX_PATH=$CONDA_PREFIX CMAKE_GENERATOR=Ninja
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1 # KTX keeps only test images in LFS

fetch() { # name url tag
  [ -d "$SRC/$1/.git" ] || git -c advice.detachedHead=false clone -q --depth 1 -b "$3" "$2" "$SRC/$1"
}
dep() { # name url tag jobs [cmake args...]
  local name=$1 url=$2 tag=$3 jobs=$4; shift 4
  [ -e "$WORK/$name.done" ] && return
  fetch "$name" "$url" "$tag"
  if [ "$name" = pinocchio ]; then git -C "$SRC/$name" submodule update -q --init --recursive --depth 1 cmake; fi
  cmake -S "$SRC/$name" -B "$SRC/$name/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POLICY_DEFAULT_CMP0074=NEW "$@"
  nice cmake --build "$SRC/$name/build" -j "$jobs"
  cmake --install "$SRC/$name/build"
  touch "$WORK/$name.done"
}
physx() { # jobs
  [ -e "$WORK/physx.done" ] && return
  # PhysX 4.1.1, the version in the SAPIEN 2.2.2 wheels. The head of the 4.1 branch is 4.1.2, whose articulation and
  # solver code gives different contacts.
  if [ ! -d "$SRC/PhysX/.git" ]; then
    git init -q "$SRC/PhysX"
    git -C "$SRC/PhysX" fetch -q --depth 1 https://github.com/NVIDIAGameWorks/PhysX ae80dede0546d652040ae6260a810e53e20a06fa
    git -C "$SRC/PhysX" checkout -q --detach FETCH_HEAD
  fi
  fetch sse2neon https://github.com/DLTcollab/sse2neon v1.9.1
  local root=$SRC/PhysX/physx
  git -C "$SRC/PhysX" checkout -q -- .
  git -C "$SRC/PhysX" apply --whitespace=nowarn "$HERE/patches/physx-4.1.1-aarch64.patch"
  CXXFLAGS="$CXXFLAGS -I$HERE/sse -I$SRC/sse2neon" PM_CMakeModules_PATH=$SRC/PhysX/externals/cmakemodules PM_PxShared_PATH=$SRC/PhysX/pxshared \
    cmake -S "$root/compiler/public" -B "$root/compiler/linux-aarch64-release" -DCMAKE_BUILD_TYPE=release \
    -DTARGET_BUILD_PLATFORM=linux -DPX_OUTPUT_ARCH=arm -DCMAKE_LIBRARY_ARCHITECTURE=aarch64-linux-gnu -DPX_GENERATE_STATIC_LIBRARIES=TRUE -DPHYSX_ROOT_DIR="$root" \
    -DPX_OUTPUT_LIB_DIR="$root" -DPX_OUTPUT_BIN_DIR="$root" -DCMAKE_INSTALL_PREFIX="$root/install"
  nice cmake --build "$root/compiler/linux-aarch64-release" -j "$1" -- -k 0
  mkdir -p "$WORK/physx-lib"
  find "$root/bin" -path '*release*' -name '*_static_64.a' -exec cp -t "$WORK/physx-lib" {} +
  touch "$WORK/physx.done"
}

easy_profiler_headers() { # the renderer includes them; without BUILD_WITH_EASY_PROFILER every macro is empty
  fetch easy_profiler https://github.com/yse/easy_profiler v2.1.0
  cp -r "$SRC/easy_profiler/easy_profiler_core/include/easy" "$CONDA_PREFIX/include/"
}

PIDS=() NAMES=()
bg() { local n=$1; shift; ("$@") >"$LOG/$n.log" 2>&1 & PIDS+=($!); NAMES+=("$n"); }
join() {
  local bad=0
  for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then echo "ok   ${NAMES[$i]}"; else echo "FAIL ${NAMES[$i]} (see $LOG/${NAMES[$i]}.log)"; bad=1; fi
  done
  PIDS=() NAMES=()
  return $bad
}

deps1() {
  local j=$(( JOBS / 4 > 0 ? JOBS / 4 : 1 ))
  bg physx physx $((2 * j))
  bg assimp dep assimp https://github.com/assimp/assimp v5.2.3 $((2 * j)) -DASSIMP_BUILD_TESTS=OFF -DASSIMP_WARNINGS_AS_ERRORS=OFF
  bg ktx dep ktx https://github.com/KhronosGroup/KTX-Software v4.0.0 $j -DKTX_FEATURE_TESTS=OFF -DKTX_FEATURE_TOOLS=OFF \
    -DKTX_FEATURE_LOADTEST_APPS=OFF -DBASISU_SUPPORT_SSE=OFF -DCMAKE_SYSTEM_PROCESSOR=aarch64
  bg cppad dep cppad https://github.com/coin-or/CppAD 20210000.6 1
  bg console_bridge dep console_bridge https://github.com/ros/console_bridge 0.3.2 1
  bg urdfdom_headers dep urdfdom_headers https://github.com/ros/urdfdom_headers 1.0.5 1
  bg eigen dep eigen https://gitlab.com/libeigen/eigen.git 3.4.0 1 -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF
  bg spdlog dep spdlog https://github.com/gabime/spdlog v1.8.2 1 -DSPDLOG_BUILD_EXAMPLE=OFF
  bg glfw dep glfw https://github.com/glfw/glfw 3.3.3 1 -DGLFW_BUILD_DOCS=OFF -DGLFW_BUILD_EXAMPLES=OFF \
    -DGLFW_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=ON
  bg easy_profiler easy_profiler_headers
  bg vulkan_headers dep vulkan_headers https://github.com/KhronosGroup/Vulkan-Headers v1.3.224 1
  join
}
deps2() {
  bg urdfdom dep urdfdom https://github.com/ros/urdfdom 1.0.4 "$JOBS"
  join
  bg pinocchio dep pinocchio https://github.com/stack-of-tasks/pinocchio v2.5.6 "$JOBS" -DBUILD_TESTING=OFF \
    -DBUILD_PYTHON_INTERFACE=OFF -DBUILD_WITH_AUTODIFF_SUPPORT=ON -DBUILD_WITH_URDF_SUPPORT=ON
  join
}
sapien() {
  local repo=$SRC/SAPIEN
  fetch SAPIEN https://github.com/haosulab/SAPIEN 2.2.1
  cd "$repo"
  if [ ! -e "$WORK/sapien-patched.done" ]; then
    git -c url."https://github.com/".insteadOf=git@github.com: submodule update -q --init 3rd_party/pybind11 3rd_party/tinyxml2 \
      3rd_party/sapien-vulkan-2 3rd_party/simsense
    git -C 3rd_party/sapien-vulkan-2 submodule update -q --init 3rd_party/glslang
    git -C 3rd_party/sapien-vulkan-2 submodule update -q --init 3rd_party/SPIRV-Cross
    git -C 3rd_party/sapien-vulkan-2 submodule update -q --init 3rd_party/imgui
    git -C 3rd_party/sapien-vulkan-2 submodule update -q --init 3rd_party/ImGuizmo
    git apply --whitespace=nowarn "$HERE/patches/sapien-2.2.1-aarch64.patch"
    git -C 3rd_party/sapien-vulkan-2 apply --whitespace=nowarn "$HERE/patches/sapien-vulkan-2-aarch64.patch"
    git -C 3rd_party/simsense apply --whitespace=nowarn "$HERE/patches/simsense-aarch64.patch"
    echo 2.2.2 > python/VERSION
    echo '__version__="2.2.2"' > python/py_package/version.py
    touch "$WORK/sapien-patched.done"
  fi
  export CUDA_PATH=${CUDA_PATH-/usr/local/cuda}
  local simsense=OFF
  if [ -x "$CUDA_PATH/bin/nvcc" ]; then
    simsense=ON
    export CUDACXX=$CUDA_PATH/bin/nvcc CUDAHOSTCXX=$CXX CUDAFLAGS="-fPIC -I$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
  fi
  if [ ! -e "$CUDA_PATH/lib64/libcudart_static.a" ]; then
    echo "No CUDA toolkit at '$CUDA_PATH': building without the ray tracing denoiser" >&2
    unset CUDA_PATH
  fi
  # SAPIEN's CMake files overwrite CXXFLAGS, so the patches read these flags from SAPIEN_CXX_FLAGS instead.
  SAPIEN_BUNDLE_RPATH="\$ORIGIN:$CONDA_PREFIX/lib" SAPIEN_CXX_FLAGS=$CXXFLAGS SAPIEN_BUILD_JOBS=$JOBS SAPIEN_BUILD_ARGS="-k 0" SAPIEN_CMAKE_ARGS="-DSAPIEN_SERVER=OFF -DSAPIEN_COACD=OFF -DSAPIEN_SIMSENSE=$simsense -DSAPIEN_PHYSX_LIB_DIR=$WORK/physx-lib \
    -DCMAKE_MODULE_PATH=$repo/cmake -DVulkan_LIBRARY=$VULKAN_LIB -DVulkan_INCLUDE_DIR=$CONDA_PREFIX/include" \
    nice python setup.py --no-kuafu bdist_wheel --dist-dir "$WORK/dist" >"$LOG/sapien.log" 2>&1 \
    || { echo "FAIL sapien (see $LOG/sapien.log)"; exit 1; }
  ls "$WORK"/dist/*.whl
}

case $STAGE in
  all) deps1; deps2; sapien ;;
  deps1|deps2|sapien) $STAGE ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
