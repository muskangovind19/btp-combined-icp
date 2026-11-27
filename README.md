# Trimmed-FRICP: 3D Reconstruction and Point Cloud Registration

A unified C++17 and Python pipeline for multi-view 3D point cloud registration under partial overlap, sensor noise, and outliers. Developed as a Bachelor Thesis Project (BTP) in the Department of Electrical Engineering, Indian Institute of Technology Kharagpur.

## Overview

Classical Iterative Closest Point (ICP) degrades when scans have low overlap or background clutter. Two established variants address opposite halves of this problem:
- **FRICP** (Zhang et al., 2022) applies a bounded Welsch loss and safeguarded $\mathfrak{se}(3)$ Anderson Acceleration, but initializes its Welsch scale $\nu_{\max}$ over *all* source points, causing degradation below 50% overlap.
- **TrICP** (Chetverikov et al., 2002) uses Least Trimmed Squares with automatic overlap estimation ($\hat{\xi}$), but weights all kept correspondences equally and remains sensitive to outliers inside the overlapping region.

**Trimmed-FRICP** combines both methods with one targeted modification: computing the initial Welsch scale $\nu_{\max}$ strictly over the linear-time trimmed correspondence subset $\mathcal{I}_0$, paired with automatic overlap estimation, interior Welsch weighting, and safeguarded $\mathfrak{se}(3)$ Anderson Acceleration.

## Implemented Solvers

All five solvers are re-implemented from scratch in C++17 over the same exact ANN k-d tree and Eigen 3 backend for fair C++-vs.-C++ comparisons:

| Mode Flag | Method | Key Features |
| :--- | :--- | :--- |
| `icp` | Classical ICP | Point-to-point SVD alignment over all correspondences |
| `tricp` | Trimmed ICP | $O(N)$ `std::nth_element` trimming + automatic $\xi$ selection ($\lambda = 2$) |
| `aa_tricp` | Anderson-Accelerated TrICP | TrICP with safeguarded $\mathfrak{se}(3)$ Anderson Acceleration ($m = 5$) |
| `fricp` | Fast and Robust ICP | Welsch weighting, $\nu$-annealing, and safeguarded $\mathfrak{se}(3)$ AA |
| `trimmed_fricp` | **Trimmed-FRICP (Proposed)** | Trimmed $\nu_{\max}$ initialization + Welsch weighting + safeguarded $\mathfrak{se}(3)$ AA |

## Repository Structure

```text
btp-combined-icp/
├── cpp_kdtree_engine/      # C++17 / Eigen 3 / ANN 1.1.2 registration engine & CMake config
├── python_pipeline/
│   ├── main.py             # Stereo-pair Structure-from-Motion (SfM) triangulation
│   └── stitch.py           # Normalization, Python-to-C++ CLI bridge, & Python FRICP baseline
├── data/                   # Real-world IIT Kharagpur statue SfM scans (front.ply, side.ply)
├── results/                # Benchmark plots, CSV outputs, and aligned .ply point clouds
├── run_eval.py             # Synthetic partial-overlap & outlier benchmark script
└── README.md
```

## Prerequisites

- **C++ Engine:** C++17 compiler (Clang / GCC), CMake ($\ge 3.14$), Eigen 3, ANN 1.1.2
- **Python Pipeline:** Python 3.12+, `numpy`, `scipy`, `matplotlib`
- **Visualization (Optional):** MeshLab (for inspecting `.ply` clouds and background cleanup)

## Build & Usage

### 1. Build the C++17 Registration Engine
```bash
cd cpp_kdtree_engine
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cd ..
```

### 2. Set Up the Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib
```

### 3. Run the Synthetic Overlap Benchmark
```bash
python run_eval.py
```
Outputs accuracy/timing logs and plots to `results/`.

### 4. Stitch Real Multi-View SfM Point Clouds
```bash
# Compiled C++ ANN Trimmed-FRICP backend
python python_pipeline/stitch.py \
    --target data/front.ply \
    --source data/side.ply \
    --backend cpp \
    --method trimmed_fricp \
    --out results/stitched_trimmed_fricp.ply

# Pure-Python SciPy FRICP baseline
python python_pipeline/stitch.py \
    --target data/front.ply \
    --source data/side.ply \
    --backend python \
    --out results/stitched_python_fricp.ply
```

## Key Experimental Results

### Synthetic Overlap Ablation (20 Trials, Seeds 0–19)
Evaluated on a 3,500-point asymmetric 3D cloud normalized to unit diagonal with $20^\circ$ rotation, Gaussian noise ($\sigma = 0.002$, additive noise floor $\sqrt{3}\sigma \approx 0.00346$), and 10% uniform outliers under automatic $\xi$ estimation (Apple MacBook Air M2, macOS):

| Overlap | Method | Mean ± Std RMSE | Median RMSE | Success (`< 0.01`) | Mean C++ Time (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **25%** | TrICP | **0.17552 ± 0.05691** | **0.18669** | 0.0% | 91.1 |
| **25%** | FRICP | 0.24387 ± 0.04361 | 0.25582 | 0.0% | 517.9 |
| **25%** | Trimmed-FRICP | 0.19730 ± 0.07302 | 0.20997 | 0.0% | 472.3 |
| **40%** | TrICP | 0.08513 ± 0.03790 | 0.07873 | 0.0% | 63.9 |
| **40%** | AA-TrICP | 0.08453 ± 0.03934 | 0.07863 | 0.0% | **59.1** |
| **40%** | FRICP | 0.09886 ± 0.03858 | 0.10283 | 5.0% | 404.3 |
| **40%** | **Trimmed-FRICP** | **0.03921 ± 0.04659** | **0.00353** | **60.0%** | 265.5 |
| **60%** | FRICP | **0.00349 ± 0.00004** | **0.00348** | **100.0%** | 234.0 |
| **60%** | Trimmed-FRICP | 0.00703 ± 0.01543 | **0.00348** | 95.0% | 149.8 |
| **80%** | FRICP | **0.00347 ± 0.00003** | **0.00347** | **100.0%** | 134.8 |
| **80%** | **Trimmed-FRICP** | **0.00347 ± 0.00003** | **0.00347** | **100.0%** | 98.1 |

- **40% overlap sweet spot:** Trimmed-FRICP raises registration success from 5.0% (FRICP) and 0.0% (TrICP) to **60.0%** while running **34.3% faster** than C++ FRICP.
- **25% overlap limitation:** Automatic $\hat{\xi}$ with $\lambda = 2$ overestimates very low overlap ($\hat{\xi} \in [0.40, 1.00]$), preventing convergence below 0.01 RMSE for all auto-$\xi$ methods.

### Real-World SfM Stitching (IIT Kharagpur Statue, 1,355 Combined Vertices)
- **End-to-end speedup:** `0.079 s` (C++ ANN Trimmed-FRICP, `70.03 ms` core) vs. `1.449 s` (Python FRICP) — an **18.3×** engineering speedup.
- **Alignment verification:** Median nearest-neighbour error dropped **64.8%** (`0.11354 → 0.03996`), bidirectional Chamfer distance dropped **46.8%** (`0.11818 → 0.06283`), with $\det(R) = +1.000000$.
- **Post-processing:** Removing isolated SfM background clusters in MeshLab produced a clean **1,194-vertex** statue point cloud.

## References

1. P. J. Besl and N. D. McKay, *"A Method for Registration of 3-D Shapes,"* IEEE TPAMI, 1992.
2. K. S. Arun, T. S. Huang, and S. D. Blostein, *"Least-Squares Fitting of Two 3-D Point Sets,"* IEEE TPAMI, 1987.
3. D. Chetverikov et al., *"The Trimmed Iterative Closest Point Algorithm,"* ICPR, 2002.
4. J. Zhang, Y. Yao, and B. Deng, *"Fast and Robust Iterative Closest Point,"* IEEE TPAMI, 2022.
5. S. Arya et al., *"An Optimal Algorithm for Approximate Nearest Neighbor Searching in Fixed Dimensions,"* JACM, 1998.

## Author

**Muskan** (Roll No.: 23EE38009)  
M.Tech Dual Degree, Department of Electrical Engineering, IIT Kharagpur  
Supervised by **Dr. Sanjay Ghosh**
