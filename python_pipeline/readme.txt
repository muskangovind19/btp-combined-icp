========================================================================
3D TARGET RECONSTRUCTION & FAST ROBUST ICP ALIGNMENT
========================================================================

PROJECT OVERVIEW
------------------------------------------------------------------------
This project contains a complete Python pipeline for reconstructing 3D 
point clouds from 2D multi-view images and seamlessly aligning them. 
It utilizes a custom Fast and Robust Iterative Closest Point (ICP) 
algorithm to overcome standard ICP failures caused by scale mismatches, 
poor initial alignments, and background noise.

The core algorithm implements spatial normalization, a Majorization-
Minimization (MM) solver with Welsch weights for outlier rejection, and 
Anderson Acceleration mapped to the se(3) Lie algebra for rapid, stable 
convergence.


PROJECT STRUCTURE
------------------------------------------------------------------------
* images/       : Directory containing the input 2D photographs.
* main.py       : The Structure from Motion (SfM) script. Generates raw 
                  3D point clouds from photos using SIFT, Lowe's Ratio 
                  Test, RANSAC, and 3D triangulation.
* stitch.py     : The core registration script. Normalizes spatial 
                  coordinates and executes the Fast & Robust ICP algorithm.
* view_final.py : Interactive visualization script to inspect the aligned 
                  point clouds locally in a web browser.
* .venv/        : Python virtual environment directory.


INSTALLATION & SETUP
------------------------------------------------------------------------
1. Create and activate a virtual environment:
   python3 -m venv .venv
   source .venv/bin/activate  (Mac/Linux)
   .venv\Scripts\activate     (Windows)

2. Install dependencies:
   pip install opencv-contrib-python numpy scipy plotly


EXECUTION PIPELINE
------------------------------------------------------------------------
STEP 1: Generate Partial Point Clouds
- Place images of the "front" view into the /images folder.
- Run: python main.py
- Rename the resulting output.ply to front.ply.
- Clear the /images folder, insert "side" view images, and run main.py 
  again. Rename this output to side.ply.

STEP 2: Fast & Robust Registration
- Ensure front.ply and side.ply are in the root directory.
- Run: python stitch.py
- The script will center and scale the clouds, apply the Welsch robust 
  metric to ignore noise, and output final_statue_accelerated.ply.

STEP 3: Visualization
- Run: python view_final.py
- This will open a browser window displaying the intertwined 3D geometries.

STEP 4: Post-Processing Cleanup
- Open final_statue_accelerated.ply in MeshLab.
- Use the "Select Vertices" tool to highlight any sparse, isolated 
  background noise clusters ignored by the algorithm.
- Delete the selected vertices and go to File > Export Mesh As...
- Save as project_submission_final.ply.


ALGORITHMIC HIGHLIGHTS
------------------------------------------------------------------------
* Robust Outlier Rejection: Replaces standard l2 minimization with a 
  Welsch function, allowing the solver to dynamically assign near-zero 
  weights to background noise and focus entirely on target geometry.
* Lie Algebra Acceleration: Implements Anderson Acceleration on the 
  transformation matrices by temporarily mapping them from SE(3) to the 
  linear se(3) vector space using matrix logarithms, ensuring valid 
  rotations while drastically speeding up convergence.
* Strict Stabilization: Enforces an energy check that rejects accelerated 
  steps if they fail to strictly decrease the global Welsch energy metric.
========================================================================