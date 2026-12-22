cmake_minimum_required(VERSION 3.22)
project(vkop_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Android")
    message(FATAL_ERROR
        "Configure with the NDK toolchain: "
        "-DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake")
endif()

# The vkop library tree lives at the repository root. Android builds do not
# compile shaders (glslc/Python are host tools), do not build the host-only
# executables/tests, and turn on the Android Vulkan platform surface.
set(VKOP_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../..")
set(VKOP_BUILD_SHADERS OFF CACHE BOOL "" FORCE)
set(ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(ENABLE_BENCHMARK OFF CACHE BOOL "" FORCE)
set(ENABLE_EXAMPLE OFF CACHE BOOL "" FORCE)
set(ENABLE_LLM_CHAT OFF CACHE BOOL "" FORCE)
set(ENABLE_IMAGE_GEN OFF CACHE BOOL "" FORCE)
set(ENABLE_CUDA_LAUNCH OFF CACHE BOOL "" FORCE)
set(VKOP_CUDA_BRIDGE OFF CACHE BOOL "" FORCE)
set(USE_PLATFORM_ANDROID ON CACHE BOOL "" FORCE)
set(USE_PLATFORM_XCB OFF CACHE BOOL "" FORCE)
set(USE_PLATFORM_XLIB OFF CACHE BOOL "" FORCE)

add_subdirectory("${VKOP_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/vkop")

add_library(vkop_jni SHARED vkop_jni.cpp)
target_include_directories(vkop_jni PRIVATE
    "${VKOP_ROOT}"
    "${VKOP_ROOT}/include"
    "${VKOP_ROOT}/llm/exporter/driver"
    "${VKOP_ROOT}/llm/tokenizer"
)
target_link_libraries(vkop_jni PRIVATE
    vkop
    vload
    tokenizer
    android
    log
)
target_compile_options(vkop_jni PRIVATE -Wall -Wextra -Werror)
