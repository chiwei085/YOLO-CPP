#!/usr/bin/env bash
# Build the two release archives into dist/ and check that each one works:
#
#   yoco-<version>-linux-x86_64.tar.gz          the `yoco` command, with every
#                                               library it needs
#   yolo_cpp-sdk-<version>-linux-x86_64.tar.gz  headers, libyolo_cpp.a, ONNX
#                                               Runtime, CMake and pkg-config
#                                               files, for projects that do
#                                               not build with mcpp
#
# Needs mcpp; the SDK check also needs cmake and a C++20 compiler.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
version=$(sed -n 's/^version *= *"\(.*\)"/\1/p' mcpp.toml | head -1)
platform=linux-x86_64
dist=$root/dist
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
rm -rf "$dist"
mkdir -p "$dist"

tools/fetch_models.sh
model=$root/tests/assets/models/yolov8n.onnx
image=$root/examples/assets/detect_demo.jpg

# --- the command -----------------------------------------------------------
cli=yoco-$version-$platform
mcpp pack yoco --mode self-contained -o "$work/cli.tar.gz"
mkdir "$work/cli"
tar xzf "$work/cli.tar.gz" -C "$work/cli" --strip-components=1
cp README.md "$work/cli/README.md"
mv "$work/cli" "$work/$cli"
tar czf "$dist/$cli.tar.gz" -C "$work" "$cli"

env -i "$work/$cli/yoco" predict "$model" "$image" --save "$work/cli.jpg"

# --- the SDK ---------------------------------------------------------------
sdk=yolo_cpp-sdk-$version-$platform
mcpp pack yolo_cpp -o "$work/lib.tar.gz"
mkdir "$work/lib" "$work/$sdk"
tar xzf "$work/lib.tar.gz" -C "$work/lib" --strip-components=1
mkdir -p "$work/$sdk/lib/cmake/yolo_cpp" "$work/$sdk/lib/pkgconfig"
cp -r "$work/lib/include" "$work/$sdk/include"
cp "$work"/lib/lib/*/libyolo_cpp.a "$work/$sdk/lib/"
# The copy mcpp packs beside the command finds its neighbours by $ORIGIN.
cp "$work/$cli/lib/libonnxruntime.so.1" "$work/$sdk/lib/"
ln -s libonnxruntime.so.1 "$work/$sdk/lib/libonnxruntime.so"
cp -r "$work/$cli/share" "$work/$sdk/share"
cp README.md "$work/$sdk/README.md"

cat > "$work/$sdk/lib/cmake/yolo_cpp/yolo_cppConfig.cmake" <<'CMAKE'
# find_package(yolo_cpp) then target_link_libraries(app PRIVATE yolo_cpp::yolo_cpp)
get_filename_component(_yolo_cpp_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

if(NOT TARGET yolo_cpp::yolo_cpp)
  add_library(yolo_cpp::onnxruntime SHARED IMPORTED)
  set_target_properties(yolo_cpp::onnxruntime PROPERTIES
    IMPORTED_LOCATION "${_yolo_cpp_prefix}/lib/libonnxruntime.so.1"
    IMPORTED_SONAME "libonnxruntime.so.1")

  add_library(yolo_cpp::yolo_cpp STATIC IMPORTED)
  set_target_properties(yolo_cpp::yolo_cpp PROPERTIES
    IMPORTED_LOCATION "${_yolo_cpp_prefix}/lib/libyolo_cpp.a"
    INTERFACE_INCLUDE_DIRECTORIES "${_yolo_cpp_prefix}/include"
    INTERFACE_COMPILE_FEATURES cxx_std_20
    INTERFACE_LINK_LIBRARIES yolo_cpp::onnxruntime)
endif()

unset(_yolo_cpp_prefix)
CMAKE

cat > "$work/$sdk/lib/cmake/yolo_cpp/yolo_cppConfigVersion.cmake" <<CMAKE
set(PACKAGE_VERSION "$version")
if(PACKAGE_FIND_VERSION VERSION_GREATER PACKAGE_VERSION)
  set(PACKAGE_VERSION_COMPATIBLE FALSE)
else()
  set(PACKAGE_VERSION_COMPATIBLE TRUE)
  if(PACKAGE_FIND_VERSION VERSION_EQUAL PACKAGE_VERSION)
    set(PACKAGE_VERSION_EXACT TRUE)
  endif()
endif()
CMAKE

cat > "$work/$sdk/lib/pkgconfig/yolo_cpp.pc" <<PC
prefix=\${pcfiledir}/../..
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: yolo_cpp
Description: YOLO inference pipelines on ONNX Runtime
Version: $version
Cflags: -I\${includedir}
Libs: -L\${libdir} -lyolo_cpp -lonnxruntime -Wl,-rpath,\${libdir}
PC

tar czf "$dist/$sdk.tar.gz" -C "$work" "$sdk"

# A CMake project outside the repository builds against the SDK and runs.
cmake -S examples/consumer -B "$work/consumer" \
    -DCMAKE_PREFIX_PATH="$work/$sdk" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$work/consumer" > /dev/null
"$work/consumer/yolo_consumer" "$model" "$image" "$work/sdk.jpg"

ls -lh "$dist"
