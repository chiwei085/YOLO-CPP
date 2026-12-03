# The same program built with CMake against the prebuilt SDK from a release:
#
#   cmake -B build -DCMAKE_PREFIX_PATH=/path/to/yolo_cpp-sdk-<version>-linux-x86_64
#   cmake --build build
cmake_minimum_required(VERSION 3.16)
project(yolo_consumer CXX)

find_package(yolo_cpp REQUIRED)

add_executable(yolo_consumer src/main.cpp)
target_link_libraries(yolo_consumer PRIVATE yolo_cpp::yolo_cpp)
