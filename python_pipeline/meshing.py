import open3d as o3d
import numpy as np
import time

def create_surface_mesh(ply_filename: str, output_filename: str):
    print(f"Loading point cloud from {ply_filename}...")
    
    # 1. Load the Point Cloud
    pcd = o3d.io.read_point_cloud(ply_filename)
    
    if not pcd.has_points():
        print("Error: Point cloud is empty or could not be loaded.")
        return

    # 2. Estimate Normals (Crucial for Poisson Reconstruction)
    # The algorithm needs to know which way is "outside" for every single point.
    print("Estimating surface normals...")
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    
    # Ensure normals are all pointing consistently outward
    pcd.orient_normals_consistent_tangent_plane(100)

    # Optional: If your original points didn't have color, we can paint it a default clay color
    if not pcd.has_colors():
        pcd.paint_uniform_color([0.7, 0.7, 0.7]) # Light grey

    # 3. Poisson Surface Reconstruction
    # This solves a mathematical equation to wrap a continuous surface around the points.
    # 'depth' controls the detail. 8 is standard, 9 or 10 is high detail (takes more RAM).
    print("Running Poisson Surface Reconstruction (this may take a moment)...")
    start_time = time.time()
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
    print(f"Meshing completed in {time.time() - start_time:.2f} seconds.")

    # 4. Clean up the "Bubble" (Density Filtering)
    # Poisson algorithm tends to extrapolate and create a giant bubble around your object 
    # where there is no data. We use the 'densities' to cut away the fake geometry.
    print("Filtering low-density artifacts...")
    vertices_to_remove = densities < np.quantile(densities, 0.05)
    mesh.remove_vertices_by_mask(vertices_to_remove)

    # 5. Calculate Mesh Normals for proper lighting when viewing
    mesh.compute_vertex_normals()

    # 6. Export the solid mesh
    print(f"Saving solid mesh to {output_filename}...")
    o3d.io.write_triangle_mesh(output_filename, mesh)
    print("Done! You can now open this file in MeshLab or Blender.")

if __name__ == "__main__":
    INPUT_CLOUD = "final_statue_accelerated.ply"
    OUTPUT_MESH = "statue_mesh.obj" # .obj is a standard 3D model format
    
    create_surface_mesh(INPUT_CLOUD, OUTPUT_MESH)