#!/usr/bin/env bash
# Rebuild the offline ROS1 FAST-LIVO2 node without system-wide installation.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
SCANNER_ROS_PREFIX="${SCANNER_ROS_PREFIX:-$SCANNER_CONDA_BASE/envs/scanner-ros}"
SCANNER_FAST_LIVO_WORKSPACE="${SCANNER_FAST_LIVO_WORKSPACE:-$ROOT/data/fast_livo_ws}"
SCANNER_FAST_LIVO_ROOT="${SCANNER_FAST_LIVO_ROOT:-$ROOT/vendor/FAST-LIVO2}"
mkdir -p "$SCANNER_FAST_LIVO_WORKSPACE/src"
if [[ ! -d "$SCANNER_FAST_LIVO_ROOT" ]]; then
  git clone https://github.com/hku-mars/FAST-LIVO2.git "$SCANNER_FAST_LIVO_ROOT"
  git -C "$SCANNER_FAST_LIVO_ROOT" checkout 0d2c0346107b75b59934975adec9a6eeeb913c64
fi
if [[ ! -e "$SCANNER_FAST_LIVO_WORKSPACE/src/FAST-LIVO2" ]]; then
  ln -s "$SCANNER_FAST_LIVO_ROOT" "$SCANNER_FAST_LIVO_WORKSPACE/src/FAST-LIVO2"
fi
if [[ ! -d "$SCANNER_FAST_LIVO_WORKSPACE/src/rpg_vikit" ]]; then
  git clone https://github.com/xuankuzcr/rpg_vikit.git "$SCANNER_FAST_LIVO_WORKSPACE/src/rpg_vikit"
  git -C "$SCANNER_FAST_LIVO_WORKSPACE/src/rpg_vikit" checkout 6c886c8e5d83997806e00294826d528cea3581dd
fi
apply_patch_once() {
  if git -C "$1" apply --check "$2" 2>/dev/null; then
    git -C "$1" apply "$2"
  else
    git -C "$1" apply --reverse --check "$2"
  fi
}
apply_patch_once "$SCANNER_FAST_LIVO_ROOT" "$ROOT/patches/fast-livo-conda.patch"
apply_patch_once "$SCANNER_FAST_LIVO_ROOT" "$ROOT/patches/fast-livo-deskewed-scans.patch"
apply_patch_once "$SCANNER_FAST_LIVO_ROOT" "$ROOT/patches/fast-livo-opencv-threads.patch"
apply_patch_once "$SCANNER_FAST_LIVO_WORKSPACE/src/rpg_vikit" "$ROOT/patches/vikit-conda.patch"
apply_patch_once "$SCANNER_FAST_LIVO_WORKSPACE/src/rpg_vikit" "$ROOT/patches/vikit-pinhole-k3.patch"
# Use the non-templated Sophus API required by FAST-LIVO2 and Vikit.
SOPHUS_SOURCE="$ROOT/data/sophus-2012"
if [[ ! -d "$SOPHUS_SOURCE" ]]; then
  curl -fL https://codeload.github.com/strasdat/Sophus/tar.gz/58f542ea641c3dc89b75754e01a15d0e863da543 -o "$ROOT/data/sophus-2012.tar.gz"
  echo "0bce11a168eb5a7c45ebdd41a94ae0871db40a5ad71d27f2fcdecb2ca084c36a  $ROOT/data/sophus-2012.tar.gz" | sha256sum -c -
  mkdir -p "$SOPHUS_SOURCE"
  tar -xzf "$ROOT/data/sophus-2012.tar.gz" -C "$SOPHUS_SOURCE" --strip-components=1
fi
python - "$SOPHUS_SOURCE" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
source = p / 'sophus/so2.cpp'
source.write_text(source.read_text().replace('unit_complex_.real() = 1.;', 'unit_complex_.real(1.);').replace('unit_complex_.imag() = 0.;', 'unit_complex_.imag(0.);'))
(p / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.5)
project(Sophus LANGUAGES CXX)
find_package(Eigen3 REQUIRED)
add_library(Sophus SHARED sophus/so2.cpp sophus/se2.cpp sophus/so3.cpp sophus/se3.cpp sophus/scso3.cpp sophus/sim3.cpp)
target_link_libraries(Sophus PUBLIC Eigen3::Eigen)
target_include_directories(Sophus PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
install(TARGETS Sophus LIBRARY DESTINATION lib)
install(DIRECTORY sophus DESTINATION include FILES_MATCHING PATTERN "*.h")
configure_file(SophusConfig.cmake.in SophusConfig.cmake @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/SophusConfig.cmake DESTINATION share/Sophus/cmake)
''')
(p / 'SophusConfig.cmake.in').write_text('''set(Sophus_LIBRARIES "@CMAKE_INSTALL_PREFIX@/lib/libSophus.so")
set(Sophus_INCLUDE_DIRS "@CMAKE_INSTALL_PREFIX@/include")
set(Sophus_INCLUDE_DIR "@CMAKE_INSTALL_PREFIX@/include")
set(Sophus_LIBRARY_DIRS "@CMAKE_INSTALL_PREFIX@/lib")
''')
PY
set +u # RoboStack activation hooks read optional variables directly.
source "$SCANNER_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$SCANNER_ROS_PREFIX"
set -u
# cv_bridge still calls the NumPy alias removed in NumPy 2.5.
python - <<'PY'
from pathlib import Path
import cv_bridge
p = Path(cv_bridge.__file__).with_name('core.py')
p.write_text(p.read_text().replace('.tostring()', '.tobytes()'))
PY
cmake -S "$SOPHUS_SOURCE" -B "$SOPHUS_SOURCE/build" -DCMAKE_INSTALL_PREFIX="$SCANNER_ROS_PREFIX" -DCMAKE_CXX_STANDARD=14 \
  -DCMAKE_BUILD_TYPE=Release  # without it Sophus builds at -O0 and dominates SLAM time
cmake --build "$SOPHUS_SOURCE/build" -j "${SCANNER_BUILD_JOBS:-4}"
cmake --install "$SOPHUS_SOURCE/build"
# FAST-LIVO2 bundles the Livox message headers needed for bag playback.
# The hardware driver and SDK are unnecessary for this offline workspace.
if [[ -d "$SCANNER_FAST_LIVO_WORKSPACE/src/livox_ros_driver" ]]; then
  touch "$SCANNER_FAST_LIVO_WORKSPACE/src/livox_ros_driver/CATKIN_IGNORE"
fi
cd "$SCANNER_FAST_LIVO_WORKSPACE"
catkin_make -j "${SCANNER_BUILD_JOBS:-4}" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17
