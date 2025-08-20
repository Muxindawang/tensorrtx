cmake_minimum_required(VERSION 3.8)

project(lenet)

# add_definitions(-std=c++14)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(TARGET_NAME "lenet")
set(TensorRT_VERSION "8" CACHE STRING "Choose TensorRT version (8 or 10)")
option(CUDA_USE_STATIC_CUDA_RUNTIME OFF)
set(CMAKE_BUILD_TYPE Debug)

include_directories(${PROJECT_SOURCE_DIR}/include)

include_directories(/home/ll/Documents/app/cuda/TensorRT-8.6.1.6/include/)
link_directories(/home/ll/Documents/app/cuda/TensorRT-8.6.1.6/lib/)

# include and link dirs of cuda and tensorrt, you need adapt them if yours are different
# cuda
include_directories(/usr/local/cuda/include)
link_directories(
  /usr/local/cuda/lib64
  
)
# tensorrt
include_directories(/usr/include/x86_64-linux-gnu/)
link_directories(/usr/lib/x86_64-linux-gnu/)

FILE(GLOB SRC_FILES ${PROJECT_SOURCE_DIR}/lenet5.cpp ${PROJECT_SOURCE_DIR}/include/*.h)

add_executable(${TARGET_NAME} ${SRC_FILES})
target_link_libraries(${TARGET_NAME} nvinfer nvonnxparser cudnn cudart)

add_definitions(-O2 -pthread)

