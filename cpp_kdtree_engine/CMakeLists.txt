cmake_minimum_required(VERSION 3.10)
project(ICP_ANN_Pipeline)

set(CMAKE_CXX_STANDARD 14)

# Point to the existing ANN headers and Homebrew's Eigen locations
include_directories(
    ${CMAKE_SOURCE_DIR}/ann_1.1.2/include/ANN
    /opt/homebrew/include/eigen3 
    /usr/local/include/eigen3
)

add_executable(icp_pipeline main.cpp)

# Link the library directly from its build folder
target_link_libraries(icp_pipeline ${CMAKE_SOURCE_DIR}/ann_1.1.2/lib/libANN.a)
