cmake_minimum_required(VERSION 3.20)
project(geant4Xsiggen_local LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Geant4 installation hint (local PC): /home/thnam/Geant4/lib/cmake/Geant4
find_package(Geant4 REQUIRED ui_all vis_all)
include(${Geant4_USE_FILE})

include_directories(${PROJECT_SOURCE_DIR}/include)

file(GLOB sources CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/*.cc)
add_executable(geant4Xsiggen ${sources})
target_link_libraries(geant4Xsiggen ${Geant4_LIBRARIES})

# Copy macros next to the binary for convenient interactive runs.
add_custom_command(TARGET geant4Xsiggen POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:geant4Xsiggen>/macros
  COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${PROJECT_SOURCE_DIR}/macros $<TARGET_FILE_DIR:geant4Xsiggen>/macros
)

