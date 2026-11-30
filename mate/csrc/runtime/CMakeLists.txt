cmake_minimum_required(VERSION 3.16)
project(mate_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MATE_ENABLE_CUDA "Enable optional CUDA kernel bridge for mate-serve" OFF)
option(MATE_WERROR "Treat compiler warnings as errors" OFF)
set(MATE_MOJO_LIB_PATH "" CACHE FILEPATH "Optional default path to Mojo libmate.so")
set(MATE_CUDA_ARCH "80;89;90;120" CACHE STRING "Target CUDA SM architectures when MATE_ENABLE_CUDA=ON")

find_package(Threads REQUIRED)

set(MATE_RUNTIME_COMPILE_FLAGS -O2 -Wall -Wextra)
if(MATE_WERROR)
    list(APPEND MATE_RUNTIME_COMPILE_FLAGS -Werror)
endif()

set(MATE_DETECTED_MOJO_LIB "")
if(NOT "${MATE_MOJO_LIB_PATH}" STREQUAL "")
    set(MATE_DETECTED_MOJO_LIB "${MATE_MOJO_LIB_PATH}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../libmate.so")
    get_filename_component(MATE_DETECTED_MOJO_LIB "${CMAKE_CURRENT_SOURCE_DIR}/../../libmate.so" REALPATH)
endif()

add_executable(mate-serve
    mate_serve.cpp
)
target_include_directories(mate-serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(mate-serve PRIVATE ${MATE_RUNTIME_COMPILE_FLAGS})
target_link_libraries(mate-serve PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

add_library(mate_runtime SHARED
    mate_serve.cpp
)
set_target_properties(mate_runtime PROPERTIES OUTPUT_NAME "mate_runtime")
target_compile_definitions(mate_runtime PRIVATE MATE_RUNTIME_SHARED_LIB)
target_include_directories(mate_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(mate_runtime PRIVATE ${MATE_RUNTIME_COMPILE_FLAGS})
target_link_libraries(mate_runtime PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

if(NOT "${MATE_DETECTED_MOJO_LIB}" STREQUAL "")
    target_compile_definitions(mate-serve PRIVATE MATE_DEFAULT_MOJO_LIB_PATH="${MATE_DETECTED_MOJO_LIB}")
    target_compile_definitions(mate_runtime PRIVATE MATE_DEFAULT_MOJO_LIB_PATH="${MATE_DETECTED_MOJO_LIB}")
endif()

if(MATE_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    add_library(mate_runtime_cuda STATIC
        cuda_runtime_kernels.cu
    )
    set_target_properties(mate_runtime_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${MATE_CUDA_ARCH}"
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(mate_runtime_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
    )
    target_link_libraries(mate_runtime_cuda PRIVATE CUDA::cudart)

    target_compile_definitions(mate-serve PRIVATE MATE_HAS_CUDA=1 MATE_ENABLE_CUDA=1)
    target_compile_definitions(mate_runtime PRIVATE MATE_HAS_CUDA=1 MATE_ENABLE_CUDA=1)
    target_link_libraries(mate-serve PRIVATE mate_runtime_cuda CUDA::cudart)
    target_link_libraries(mate_runtime PRIVATE mate_runtime_cuda CUDA::cudart)
endif()

install(TARGETS mate-serve mate_runtime
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
)
