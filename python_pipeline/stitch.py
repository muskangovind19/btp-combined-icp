import os
import time
import argparse
import tempfile
import subprocess
import numpy as np
from scipy.spatial import KDTree
from scipy.linalg import logm, expm
from typing import Tuple

DEFAULT_CPP_EXE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "cpp_kdtree_engine", "build", "icp_pipeline")
)


def read_ply(filename: str) -> np.ndarray:
    print(f"Loading {filename}...")
    with open(filename, "r") as f:
        lines = f.readlines()
    end_header_idx = next(i for i, line in enumerate(lines) if "end_header" in line)
    points = [
        [float(p) for p in line.split()[:3]]
        for line in lines[end_header_idx + 1 :]
        if len(line.split()) >= 3
    ]
    return np.array(points, dtype=np.float64)


def save_ply(filename: str, points: np.ndarray) -> None:
    with open(filename, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, points, fmt="%f %f %f")
    print(f"Saved combined point cloud to {filename}")


def normalize_cloud(cloud: np.ndarray) -> np.ndarray:
    centroid = np.mean(cloud, axis=0)
    centered = cloud - centroid
    max_dist = np.max(np.linalg.norm(centered, axis=1))
    return centered / max_dist


def calculate_svd_alignment(
    source_pts: np.ndarray, target_pts: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    total_weight = np.sum(weights)
    mu_source = (weights @ source_pts) / total_weight
    mu_target = (weights @ target_pts) / total_weight
    H = ((source_pts - mu_source) * weights[:, None]).T @ (target_pts - mu_target)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    t = mu_target - R @ mu_source
    return R, t


def calculate_welsch_energy(
    source_pts: np.ndarray, matched_target_pts: np.ndarray, nu: float
) -> float:
    sq_dists = np.sum((source_pts - matched_target_pts) ** 2, axis=1)
    return float(np.sum(1.0 - np.exp(-sq_dists / (2.0 * nu**2))))


def compose_transformation_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def fast_robust_icp_python(
    source: np.ndarray,
    target: np.ndarray,
    max_iterations: int = 50,
    tolerance: float = 1e-5,
    memory_size: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    print("Running Python Fast & Robust ICP...")
    moving_cloud = np.copy(source)
    target_tree = KDTree(target)
    current_transform = np.eye(4)

    init_distances, _ = target_tree.query(moving_cloud)
    nu_max = 3.0 * np.median(init_distances)
    target_neighbors_dists, _ = target_tree.query(target, k=7)
    nu_min = np.median(target_neighbors_dists[:, 1:]) / (3.0 * np.sqrt(3.0))
    nu = nu_max

    while nu >= nu_min:
        prev_error = float("inf")
        X_history, G_history, F_history = [], [], []

        for _ in range(max_iterations):
            transformed = (current_transform[:3, :3] @ moving_cloud.T).T + current_transform[:3, 3]
            distances, indices = target_tree.query(transformed)
            matched_targets = target[indices]

            weights = np.exp(-(distances**2) / (2.0 * nu**2))
            R_step, t_step = calculate_svd_alignment(transformed, matched_targets, weights)
            next_transform = compose_transformation_matrix(R_step, t_step) @ current_transform

            x_k = logm(current_transform).real
            g_k = logm(next_transform).real
            f_k = g_k - x_k

            X_history.append(x_k.flatten())
            G_history.append(g_k.flatten())
            F_history.append(f_k.flatten())
            if len(X_history) > memory_size + 1:
                X_history.pop(0)
                G_history.pop(0)
                F_history.pop(0)

            history_len = len(X_history) - 1
            if history_len > 0:
                F_k = F_history[-1]
                delta_F = np.column_stack([F_history[j + 1] - F_history[j] for j in range(history_len)])
                delta_G = np.column_stack([G_history[j + 1] - G_history[j] for j in range(history_len)])
                theta, _, _, _ = np.linalg.lstsq(delta_F, F_k, rcond=None)
                g_acc = G_history[-1] - delta_G @ theta
                acc_transform = expm(g_acc.reshape(4, 4)).real

                cloud_acc = (acc_transform[:3, :3] @ moving_cloud.T).T + acc_transform[:3, 3]
                _, idx_acc = target_tree.query(cloud_acc)
                e_acc = calculate_welsch_energy(cloud_acc, target[idx_acc], nu)

                cloud_std = (next_transform[:3, :3] @ moving_cloud.T).T + next_transform[:3, 3]
                e_std = calculate_welsch_energy(cloud_std, matched_targets, nu)

                current_transform = acc_transform if e_acc < e_std else next_transform
            else:
                current_transform = next_transform

            mean_error = float(np.mean(distances))
            if abs(prev_error - mean_error) < tolerance:
                break
            prev_error = mean_error

        if nu == nu_min:
            break
        nu = max(nu / 2.0, nu_min)

    return current_transform[:3, :3], current_transform[:3, 3]


def run_cpp_ann_registration(
    source: np.ndarray,
    target: np.ndarray,
    method: str = "trimmed_fricp",
    xi: float = -1.0,
    exe_path: str = DEFAULT_CPP_EXE,
) -> Tuple[np.ndarray, np.ndarray]:
    print(f"Running C++ ANN Engine ({method}, xi={'auto' if xi < 0 else xi})...")
    with tempfile.TemporaryDirectory() as tmp:
        src_f = os.path.join(tmp, "src.txt")
        dst_f = os.path.join(tmp, "dst.txt")
        out_f = os.path.join(tmp, "out.txt")
        np.savetxt(src_f, source, fmt="%.6f")
        np.savetxt(dst_f, target, fmt="%.6f")

        subprocess.run([exe_path, src_f, dst_f, out_f, method, str(xi)], check=True)
        with open(out_f, "r") as f:
            lines = [list(map(float, line.split())) for line in f if line.strip()]

    T = np.array(lines[:4])
    iters, time_ms, rmse, est_xi = lines[4]
    print(f"C++ Engine finished: iters={int(iters)}, time={time_ms:.2f} ms, rmse={rmse:.6f}, xi={est_xi:.2f}")
    return T[:3, :3], T[:3, 3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Point cloud stitching using C++ ANN Trimmed-FRICP or Python FRICP.")
    parser.add_argument("--target", default="front.ply", help="Target PLY file")
    parser.add_argument("--source", default="side.ply", help="Source PLY file")
    parser.add_argument("--out", default="final_statue_accelerated.ply", help="Output stitched PLY file")
    parser.add_argument("--backend", choices=["cpp", "python"], default="cpp")
    parser.add_argument("--method", choices=["icp", "tricp", "aa_tricp", "fricp", "trimmed_fricp"], default="trimmed_fricp")
    parser.add_argument("--xi", type=float, default=-1.0, help="Overlap ratio in (0,1], or -1 for automatic")
    args = parser.parse_args()

    target_cloud = normalize_cloud(read_ply(args.target))
    source_cloud = normalize_cloud(read_ply(args.source))

    start_time = time.time()
    if args.backend == "cpp":
        R, t = run_cpp_ann_registration(source_cloud, target_cloud, method=args.method, xi=args.xi)
    else:
        R, t = fast_robust_icp_python(source_cloud, target_cloud)
    print(f"Total alignment wall time: {time.time() - start_time:.3f} s")

    aligned_source = (R @ source_cloud.T).T + t
    combined_cloud = np.vstack((target_cloud, aligned_source))
    save_ply(args.out, combined_cloud)