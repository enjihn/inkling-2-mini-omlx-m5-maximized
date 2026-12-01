#!/bin/zsh
set -euo pipefail

here=${0:A:h}
repo=${here:h}
python="$repo/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    print -u2 "Install the recipe Python environment before building MLX."
    exit 1
fi
rev=36969c094354086e15d2a327a9c50feb20b9cf11
workspace="$repo/.scoped-mlx"
source_dir="$workspace/source"
build_dir="$workspace/cmake"
lib_dir="$workspace/lib"
mkdir -p "$workspace" "$lib_dir"
wheel=$("$python" - <<'PY'
from importlib.metadata import distribution
import platform
import sys
if sys.version_info[:2] != (3, 13) or platform.machine() != "arm64":
    raise SystemExit("Use the recipe's arm64 Python 3.13 environment.")
for name in ("mlx", "mlx-metal"):
    if distribution(name).version != "0.32.4":
        raise SystemExit(f"Expected {name} 0.32.4 in the recipe environment.")
print(distribution("mlx-metal").locate_file("mlx/lib").resolve())
PY
)
asset="$wheel/mlx.metallib"
expected=c6d7a3facb83568f6e4cb2cf4a8c736ee29302571a48343cb9a3a4d1cd3e3893
actual=$(shasum -a 256 "$asset")
if [[ ${actual%% *} != "$expected" ]]; then
    print -u2 "The installed Metal library differs from the qualified arm64 macOS 26.2 wheel."
    exit 1
fi

export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
cc="$DEVELOPER_DIR/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang"
if [[ "$("$cc" --version | head -1)" != 'Apple clang version 21.0.0 (clang-2100.4.1.1)' ]]; then
    print -u2 "Select Xcode with Apple clang 21.0.0 (clang-2100.4.1.1) using DEVELOPER_DIR."
    exit 1
fi
export SDKROOT=${INKLING_BUILD_SDK:-/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk}
if [[ ! -f "$SDKROOT/SDKSettings.plist" || "$(plutil -extract Version raw "$SDKROOT/SDKSettings.plist")" != 26.5 ]]; then
    print -u2 "Set INKLING_BUILD_SDK to the macOS 26.5 SDK directory."
    exit 1
fi
export MACOSX_DEPLOYMENT_TARGET=26.2
cmake="${python:h}/cmake"
if [[ ! -x "$cmake" ]]; then
    print -u2 "Install cmake 4.4.5 in the recipe environment as specified in recipe/constraints.txt."
    exit 1
fi
if [[ ! -e "$source_dir" ]]; then
    git clone --quiet --depth 1 --branch v0.32.4 https://github.com/ml-explore/mlx.git "$source_dir"
fi
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$rev" ]]; then
    print -u2 "The isolated MLX checkout differs from v0.32.4 ($rev)."
    exit 1
fi
cmp "$source_dir/mlx/backend/metal/device.h" "$wheel/../include/mlx/backend/metal/device.h"
if git -C "$source_dir" diff --quiet HEAD; then
    git -C "$source_dir" apply "$here/patches/scoped-mlx-0.32.4.patch"
fi
# Verify the whole tracked tree against the pin plus just this patch, including on a retry.
index_dir=$(mktemp -d "$workspace/index.XXXXXX")
trap 'rm -f "$index_dir/index" "$index_dir/index.lock"; rmdir "$index_dir"' EXIT
GIT_INDEX_FILE="$index_dir/index" git -C "$source_dir" read-tree "$rev"
GIT_INDEX_FILE="$index_dir/index" git -C "$source_dir" apply --cached "$here/patches/scoped-mlx-0.32.4.patch"
if ! GIT_INDEX_FILE="$index_dir/index" git -C "$source_dir" diff --quiet; then
    print -u2 "The isolated MLX checkout has changes outside the expected patch."
    exit 1
fi

"$cmake" -G 'Unix Makefiles' -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=26.2 -DCMAKE_OSX_SYSROOT="$SDKROOT" \
    -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="${cc}++" \
    -DCMAKE_COMPILE_WARNING_AS_ERROR=ON -DMLX_BUILD_METAL=ON -DMLX_METAL_JIT=OFF \
    -DBUILD_SHARED_LIBS=ON -DMLX_BUILD_PYTHON_BINDINGS=OFF \
    -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_EXAMPLES=OFF \
    -DINKLING_RELEASE_METALLIB="$asset" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
"$cmake" --build "$build_dir" --target mlx --parallel 10
cp "$build_dir/libmlx.dylib" "$lib_dir/libmlx.dylib.new"
codesign --force --sign - "$lib_dir/libmlx.dylib.new"
ln -sfn "$asset" "$lib_dir/mlx.metallib"
ln -sfn "$wheel/libjaccl.dylib" "$lib_dir/libjaccl.dylib"
mv -f "$lib_dir/libmlx.dylib.new" "$lib_dir/libmlx.dylib"
DYLD_LIBRARY_PATH="$lib_dir" PYTHONPATH="$here/runtime" "$python" -c \
    'import inkling_metal_budget; print("Loaded isolated MLX:", inkling_metal_budget.library_path)'
