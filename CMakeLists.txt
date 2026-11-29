cmake_minimum_required(VERSION 3.18)
project(qpl VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(QPL_PYTHON "Build the Python bindings" ON)
option(QPL_NATIVE "Optimise for this machine (-march=native)" OFF)

find_package(Threads REQUIRED)

add_library(qpl STATIC src/analytic.cpp src/mc.cpp src/pde.cpp)
target_include_directories(qpl PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(qpl PUBLIC Threads::Threads)
set_target_properties(qpl PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(qpl PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
  if(QPL_NATIVE)
    target_compile_options(qpl PUBLIC -march=native)
  endif()
endif()

enable_testing()
add_executable(qpl_tests tests/main.cpp tests/test_core.cpp tests/test_engines.cpp)
target_link_libraries(qpl_tests PRIVATE qpl)
add_test(NAME qpl_tests COMMAND qpl_tests)

add_executable(qpl_bench bench/bench.cpp)
target_link_libraries(qpl_bench PRIVATE qpl)

if(QPL_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_qpl python/bindings.cpp)
  target_link_libraries(_qpl PRIVATE qpl)
  if(SKBUILD)
    # pip install . (scikit-build-core): install the module into the qpl package
    install(TARGETS _qpl LIBRARY DESTINATION qpl)
  else()
    # plain CMake build: put the module next to the package's __init__.py
    set_target_properties(_qpl PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/qpl)
  endif()
endif()
