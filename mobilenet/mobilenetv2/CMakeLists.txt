cmake_minimum_required(VERSION 3.8)

project(mobilenet)

add_definitions(-std=c++11)

option(CUDA_USE_STATIC_CUDA_RUNTIME OFF)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_BUILD_TYPE Debug)

include_directories(${PROJECT_SOURCE_DIR}/include)
# include and link dirs of cuda and tensorrt, you need adapt them if yours are different
# cuda
include_directories(/usr/local/cuda/include)
link_directories(/usr/local/cuda/lib64)
# tensorrt
include_directories(/usr/include/x86_64-linux-gnu/)
link_directories(/usr/lib/x86_64-linux-gnu/)


include_directories(/home/ll/Documents/app/cuda/TensorRT-8.6.1.6/include/)
link_directories(/home/ll/Documents/app/cuda/TensorRT-8.6.1.6/lib/)

add_executable(mobilenet ${PROJECT_SOURCE_DIR}/mobilenet_v2.cpp)
target_link_libraries(mobilenet nvinfer)
target_link_libraries(mobilenet cudart)

add_definitions(-O2 -pthread)
