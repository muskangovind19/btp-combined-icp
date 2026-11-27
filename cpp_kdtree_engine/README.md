# 3D Point Cloud ICP Alignment & Spatial Indexing Benchmark

A C++ implementation of the Iterative Closest Point (ICP) algorithm for rigid 3D point cloud registration, featuring a performance benchmark comparing spatial partitioning ($O(N \log N)$ k-d trees via the ANN library) against exhaustive brute-force search ($O(N^2)$).

## Features
- **Rigid Transformation Alignment:** Computes optimal rotation matrices and translation vectors using Singular Value Decomposition (SVD) with Eigen.
- **Spatial Acceleration:** Utilizes k-d tree spatial indexing via the Approximate Nearest Neighbor (ANN) library for rapid nearest-neighbor queries.
- **Empirical Benchmarking:** Includes a built-in timer (`std::chrono`) tracking execution time deltas across iterations.

## Prerequisites
- CMake (version 3.10+)
- Eigen3 library (`brew install eigen`)
- ANN C++ Library

## Building and Running
```bash
mkdir build && cd build
cmake ..
cmake --build .
./icp_pipeline