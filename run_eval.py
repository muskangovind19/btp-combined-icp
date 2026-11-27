import os
import csv
import tempfile
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXE_PATH = os.path.join("cpp_kdtree_engine", "build", "icp_pipeline")
METHODS = ["icp", "tricp", "aa_tricp", "fricp", "trimmed_fricp"]
OVERLAPS = [0.25, 0.40, 0.60, 0.80]


def load_asymmetric_cloud(target_pts=3500):
    try:
        import open3d as o3d
        bunny = o3d.data.BunnyMesh()
        mesh = o3d.io.read_triangle_mesh(bunny.path)
        pcd = mesh.sample_points_uniformly(number_of_points=target_pts)
        pts = np.asarray(pcd.points, dtype=np.float64)
        print(f"Loaded Stanford Bunny ({len(pts)} pts)")
    except Exception as e:
        print(f"Open3D Bunny unavailable ({e}); using procedural asymmetric 3D shape.")
        rng = np.random.default_rng(42)
        t = rng.uniform(0, 2 * np.pi, target_pts)
        u = rng.uniform(0, 2 * np.pi, target_pts)
        r = 0.25 + 0.08 * np.sin(3 * t)
        x = (1.0 + r * np.cos(u)) * np.cos(t) + 0.3 * np.sin(2 * t)
        y = (1.0 + r * np.cos(u)) * np.sin(t)
        z = r * np.sin(u) + 0.4 * np.cos(t)
        pts = np.column_stack([x, y, z])

    pts -= pts.mean(axis=0)
    diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
    pts /= diag
    return pts


def make_transform(deg=20.0, axis=(0.2, 0.3, 1.0), trans=(0.04, -0.03, 0.02)):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    th = np.deg2rad(deg)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = trans
    return T


def build_pair(pts, overlap_ratio, outlier_ratio=0.10, noise_std=0.002, seed=42):
    rng = np.random.default_rng(seed)
    order = np.argsort(pts[:, 0])
    sorted_pts = pts[order]
    N = len(sorted_pts)

    split = int(0.45 * N)
    src_len = int(0.50 * N)
    n_in = int(overlap_ratio * src_len)
    n_out = src_len - n_in

    dst_clean = sorted_pts[split:]
    src_clean = sorted_pts[split - n_out : split + n_in]

    T_perturb = make_transform(deg=20.0)
    src_inliers = (src_clean @ T_perturb[:3, :3].T) + T_perturb[:3, 3]
    src_noisy = src_inliers + rng.normal(0, noise_std, src_inliers.shape)
    dst_noisy = dst_clean + rng.normal(0, noise_std, dst_clean.shape)

    n_outliers = int(outlier_ratio * len(src_noisy))
    bmin, bmax = src_noisy.min(axis=0), src_noisy.max(axis=0)
    outliers = rng.uniform(bmin, bmax, size=(n_outliers, 3))
    src_with_outliers = np.vstack([src_noisy, outliers])

    return src_with_outliers, dst_noisy, src_inliers, src_clean


def run_cpp(src, dst, method, xi=-1.0):
    with tempfile.TemporaryDirectory() as tmp:
        s_f = os.path.join(tmp, "src.txt")
        d_f = os.path.join(tmp, "dst.txt")
        o_f = os.path.join(tmp, "out.txt")
        np.savetxt(s_f, src, fmt="%.6f")
        np.savetxt(d_f, dst, fmt="%.6f")
        subprocess.run([EXE_PATH, s_f, d_f, o_f, method, str(xi)], check=True)
        with open(o_f) as f:
            lines = [list(map(float, line.split())) for line in f if line.strip()]
    T = np.array(lines[:4])
    iters, time_ms, solver_rmse, est_xi = lines[4]
    return T, int(iters), time_ms, est_xi


def main():
    pts = load_asymmetric_cloud()
    rows = []

    print("\n| Overlap | Method | GT RMSE | Iters | Time (ms) | Est. xi |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")

    for ov in OVERLAPS:
        src, dst, src_inliers, src_gt = build_pair(pts, ov)
        for m in METHODS:
            T_est, iters, time_ms, est_xi = run_cpp(src, dst, m, xi=-1.0)
            aligned = (src_inliers @ T_est[:3, :3].T) + T_est[:3, 3]
            gt_rmse = np.sqrt(np.mean(np.sum((aligned - src_gt) ** 2, axis=1)))
            rows.append({
                "overlap": int(ov * 100),
                "method": m,
                "gt_rmse": gt_rmse,
                "iters": iters,
                "time_ms": time_ms,
                "est_xi": est_xi,
            })
            print(f"| {int(ov*100)}% | {m} | {gt_rmse:.5f} | {iters} | {time_ms:.1f} | {est_xi:.2f} |")

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(7, 4.5))
    for m in METHODS:
        sub = [r for r in rows if r["method"] == m]
        plt.plot([r["overlap"] for r in sub], [r["gt_rmse"] for r in sub], marker="o", label=m)
    plt.yscale("log")
    plt.xlabel("Overlap Ratio (%)")
    plt.ylabel("Ground-Truth RMSE (log scale)")
    plt.title("Registration Accuracy vs. Overlap (Noise + 10% Outliers)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/plot_rmse_vs_overlap.png", dpi=200)

    sub40 = [r for r in rows if r["overlap"] == 40]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    names = [r["method"] for r in sub40]
    ax1.bar(names, [r["iters"] for r in sub40])
    ax1.set_title("Iterations (40% Overlap)")
    ax1.tick_params(axis="x", rotation=25)
    ax2.bar(names, [r["time_ms"] for r in sub40])
    ax2.set_title("Runtime in ms (40% Overlap)")
    ax2.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig("results/plot_speed_comparison.png", dpi=200)
    print("\nSaved CSV and plots in ./results/")


if __name__ == "__main__":
    main()
