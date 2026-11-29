cmake_minimum_required(VERSION 3.16)
project(mate_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

set(MATE_RUNTIME_COMPILE_FLAGS -O2 -Wall -Wextra)

add_executable(mate-serve
    mate_serve.cpp
)
target_include_directories(mate-serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(mate-serve PRIVATE ${MATE_RUNTIME_COMPILE_FLAGS})
target_link_libraries(mate-serve PRIVATE Threads::Threads)

add_library(mate_runtime SHARED
    mate_serve.cpp
)
set_target_properties(mate_runtime PROPERTIES OUTPUT_NAME "mate_runtime")
target_compile_definitions(mate_runtime PRIVATE MATE_RUNTIME_SHARED_LIB)
target_include_directories(mate_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(mate_runtime PRIVATE ${MATE_RUNTIME_COMPILE_FLAGS})
target_link_libraries(mate_runtime PRIVATE Threads::Threads)

install(TARGETS mate-serve mate_runtime
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
)
