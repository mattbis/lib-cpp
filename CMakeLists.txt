cmake_minimum_required(VERSION 3.14)
project(lib_cpp LANGUAGES CXX)

add_library(lib_cpp INTERFACE)
add_library(mng::lib-cpp ALIAS lib_cpp)

target_include_directories(lib_cpp INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src-cpp.dev/lib>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(lib_cpp INTERFACE cxx_std_17)
