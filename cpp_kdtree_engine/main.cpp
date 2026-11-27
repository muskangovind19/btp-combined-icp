#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <string>
#include <Eigen/Dense>
#include "ANN.h"

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;

struct Result {
    Mat4 T;
    int iters;
    double time_ms;
    double rmse;
    double xi;
};

Mat3 skew(const Vec3& w) {
    Mat3 S;
    S <<     0.0, -w.z(),  w.y(),
          w.z(),     0.0, -w.x(),
         -w.y(),  w.x(),     0.0;
    return S;
}

Mat4 se3Exp(const Vec6& v) {
    Vec3 w = v.head<3>();
    Vec3 u = v.tail<3>();
    double th = w.norm();
    Mat3 W = skew(w);
    Mat3 R, V;

    if (th < 1e-8) {
        R = Mat3::Identity() + W;
        V = Mat3::Identity() + 0.5 * W;
    } else {
        double s = std::sin(th);
        double c = std::cos(th);
        double th2 = th * th;
        double th3 = th2 * th;
        Mat3 W2 = W * W;
        R = Mat3::Identity() + (s / th) * W + ((1.0 - c) / th2) * W2;
        V = Mat3::Identity() + ((1.0 - c) / th2) * W + ((th - s) / th3) * W2;
    }

    Mat4 T = Mat4::Identity();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = V * u;
    return T;
}

Vec6 se3Log(const Mat4& T) {
    Mat3 R = T.block<3, 3>(0, 0);
    Vec3 t = T.block<3, 1>(0, 3);
    double cos_th = std::max(-1.0, std::min(1.0, 0.5 * (R.trace() - 1.0)));
    double th = std::acos(cos_th);
    Vec3 w;
    Mat3 V_inv;

    if (th < 1e-8) {
        w << 0.5 * (R(2, 1) - R(1, 2)),
             0.5 * (R(0, 2) - R(2, 0)),
             0.5 * (R(1, 0) - R(0, 1));
        V_inv = Mat3::Identity() - 0.5 * skew(w);
    } else {
        if (M_PI - th < 1e-5) {
            Eigen::SelfAdjointEigenSolver<Mat3> es(0.5 * (R + R.transpose()));
            int best = 0;
            es.eigenvalues().maxCoeff(&best);
            w = th * es.eigenvectors().col(best).normalized();
        } else {
            double k = th / (2.0 * std::sin(th));
            w << k * (R(2, 1) - R(1, 2)),
                 k * (R(0, 2) - R(2, 0)),
                 k * (R(1, 0) - R(0, 1));
        }
        Mat3 W = skew(w);
        double a = (1.0 - (th * std::sin(th)) / (2.0 * (1.0 - std::cos(th)))) / (th * th);
        V_inv = Mat3::Identity() - 0.5 * W + a * (W * W);
    }

    Vec6 v;
    v.head<3>() = w;
    v.tail<3>() = V_inv * t;
    return v;
}

std::vector<Vec3> loadCloud(const std::string& path) {
    std::ifstream file(path);
    std::vector<Vec3> pts;
    double x, y, z;
    while (file >> x >> y >> z) {
        pts.emplace_back(x, y, z);
    }
    return pts;
}

void saveResult(const std::string& path, const Result& res) {
    std::ofstream file(path);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            file << res.T(r, c) << (c < 3 ? " " : "\n");
        }
    }
    file << res.iters << " " << res.time_ms << " " << res.rmse << " " << res.xi << "\n";
}

void queryTree(ANNkd_tree* tree, const std::vector<Vec3>& src, const std::vector<Vec3>& tgt,
               const Mat4& T, std::vector<Vec3>& matched, std::vector<double>& sq_dists) {
    int n = static_cast<int>(src.size());
    matched.resize(n);
    sq_dists.resize(n);
    Mat3 R = T.block<3, 3>(0, 0);
    Vec3 t = T.block<3, 1>(0, 3);

    ANNpoint q = annAllocPt(3);
    ANNidx nn_idx[1];
    ANNdist dd[1];

    for (int i = 0; i < n; ++i) {
        Vec3 p = R * src[i] + t;
        q[0] = p.x();
        q[1] = p.y();
        q[2] = p.z();
        tree->annkSearch(q, 1, nn_idx, dd, 0.0);
        matched[i] = tgt[nn_idx[0]];
        sq_dists[i] = dd[0];
    }

    annDeallocPt(q);
}

double computeNuMin(ANNkd_tree* tree, const std::vector<Vec3>& tgt) {
    int m = static_cast<int>(tgt.size());
    int k = std::min(7, m);
    if (k <= 1) return 1e-3;

    int step = std::max(1, m / 1000);
    std::vector<double> meds;
    ANNpoint q = annAllocPt(3);
    std::vector<ANNidx> idx(k);
    std::vector<ANNdist> dd(k);

    for (int i = 0; i < m; i += step) {
        q[0] = tgt[i].x();
        q[1] = tgt[i].y();
        q[2] = tgt[i].z();
        tree->annkSearch(q, k, idx.data(), dd.data(), 0.0);
        double d_med = (k == 7) ? 0.5 * (std::sqrt(dd[3]) + std::sqrt(dd[4])) : std::sqrt(dd[k / 2]);
        meds.push_back(d_med);
    }

    annDeallocPt(q);
    std::nth_element(meds.begin(), meds.begin() + meds.size() / 2, meds.end());
    double eq = meds[meds.size() / 2];
    return std::max(eq / (3.0 * std::sqrt(3.0)), 1e-5);
}

double estimateXi(const std::vector<double>& sq_dists, double lam = 2.0) {
    std::vector<double> s = sq_dists;
    std::sort(s.begin(), s.end());
    int n = static_cast<int>(s.size());

    std::vector<double> pref(n + 1, 0.0);
    for (int i = 0; i < n; ++i) pref[i + 1] = pref[i] + s[i];

    double best_xi = 1.0;
    double best_val = 1e30;
    for (int step = 20; step <= 100; step += 5) {
        double xi = step / 100.0;
        int n_po = std::max(3, static_cast<int>(xi * n));
        double mse = pref[n_po] / n_po;
        double val = mse * std::pow(xi, -(1.0 + lam));
        if (val < best_val) {
            best_val = val;
            best_xi = xi;
        }
    }
    return best_xi;
}

double computeMedianDist(const std::vector<double>& sq_dists, const std::vector<int>& keep) {
    std::vector<double> d;
    d.reserve(keep.size());
    for (int i : keep) d.push_back(std::sqrt(sq_dists[i]));
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    return d[d.size() / 2];
}

std::vector<int> selectTrimmed(const std::vector<double>& sq_dists, int n_po) {
    int n = static_cast<int>(sq_dists.size());
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    if (n_po < n) {
        std::nth_element(idx.begin(), idx.begin() + n_po, idx.end(),
                         [&](int a, int b) { return sq_dists[a] < sq_dists[b]; });
        idx.resize(n_po);
    }
    return idx;
}

Mat4 weightedSVD(const std::vector<Vec3>& src, const std::vector<Vec3>& tgt,
                 const std::vector<int>& idx, const std::vector<double>& w) {
    double w_sum = 0.0;
    Vec3 mu_p = Vec3::Zero();
    Vec3 mu_q = Vec3::Zero();

    for (size_t k = 0; k < idx.size(); ++k) {
        int i = idx[k];
        w_sum += w[k];
        mu_p += w[k] * src[i];
        mu_q += w[k] * tgt[i];
    }
    if (w_sum < 1e-12) return Mat4::Identity();

    mu_p /= w_sum;
    mu_q /= w_sum;

    Mat3 H = Mat3::Zero();
    for (size_t k = 0; k < idx.size(); ++k) {
        int i = idx[k];
        H += w[k] * (src[i] - mu_p) * (tgt[i] - mu_q).transpose();
    }

    Eigen::JacobiSVD<Mat3> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Mat3 V = svd.matrixV();
    Mat3 R = V * svd.matrixU().transpose();
    if (R.determinant() < 0.0) {
        V.col(2) *= -1.0;
        R = V * svd.matrixU().transpose();
    }

    Mat4 T = Mat4::Identity();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = mu_q - R * mu_p;
    return T;
}

double computeEnergy(const std::vector<double>& sq_dists, const std::vector<int>& keep,
                     bool use_welsch, double nu) {
    double e = 0.0;
    double denom = 2.0 * nu * nu;
    for (int i : keep) {
        if (use_welsch) {
            e += 1.0 - std::exp(-sq_dists[i] / denom);
        } else {
            e += sq_dists[i];
        }
    }
    return e;
}

Result runRegistration(const std::vector<Vec3>& src, const std::vector<Vec3>& tgt,
                       const std::string& method, double xi_in) {
    auto t0 = std::chrono::high_resolution_clock::now();

    int n = static_cast<int>(src.size());
    int m = static_cast<int>(tgt.size());
    ANNpointArray ann_tgt = annAllocPts(m, 3);
    for (int i = 0; i < m; ++i) {
        ann_tgt[i][0] = tgt[i].x();
        ann_tgt[i][1] = tgt[i].y();
        ann_tgt[i][2] = tgt[i].z();
    }
    ANNkd_tree* tree = new ANNkd_tree(ann_tgt, m, 3);

    bool use_trim = (method == "tricp" || method == "aa_tricp" || method == "trimmed_fricp");
    bool use_welsch = (method == "fricp" || method == "trimmed_fricp");
    bool use_aa = (method == "aa_tricp" || method == "fricp" || method == "trimmed_fricp");

    Mat4 T = Mat4::Identity();
    std::vector<Vec3> matched;
    std::vector<double> sq_dists;
    queryTree(tree, src, tgt, T, matched, sq_dists);

    double xi = 1.0;
    if (use_trim) {
        xi = (xi_in > 0.0 && xi_in <= 1.0) ? xi_in : estimateXi(sq_dists);
    }
    int n_po = use_trim ? std::max(3, static_cast<int>(xi * n)) : n;

    double nu_min = use_welsch ? computeNuMin(tree, tgt) : 1.0;
    std::vector<int> init_keep = selectTrimmed(sq_dists, n_po);
    double nu_max = use_welsch ? std::max(3.0 * computeMedianDist(sq_dists, init_keep), nu_min) : 1.0;
    double nu = nu_max;

    int aa_m = 5;
    int max_inner = use_welsch ? 50 : 100;
    double tol = 1e-5;
    int total_iters = 0;

    while (true) {
        double e_prev = 1e30;
        std::vector<Vec6> G_hist;
        std::vector<Vec6> F_hist;
        Mat4 T_backup = T;

        for (int it = 0; it < max_inner; ++it) {
            std::vector<int> keep = selectTrimmed(sq_dists, n_po);
            double e_curr = computeEnergy(sq_dists, keep, use_welsch, nu);

            if (use_aa && it > 0 && e_curr >= e_prev) {
                T = T_backup;
                queryTree(tree, src, tgt, T, matched, sq_dists);
                keep = selectTrimmed(sq_dists, n_po);
                e_curr = computeEnergy(sq_dists, keep, use_welsch, nu);
            }
            e_prev = e_curr;

            std::vector<double> w(keep.size(), 1.0);
            if (use_welsch) {
                double denom = 2.0 * nu * nu;
                for (size_t k = 0; k < keep.size(); ++k) {
                    w[k] = std::exp(-sq_dists[keep[k]] / denom);
                }
            }

            Mat4 T_next = weightedSVD(src, matched, keep, w);
            total_iters++;

            if ((T_next - T).norm() < tol) {
                T = T_next;
                queryTree(tree, src, tgt, T, matched, sq_dists);
                break;
            }

            T_backup = T_next;

            if (use_aa) {
                Vec6 x_k = se3Log(T);
                Vec6 g_k = se3Log(T_next);
                Vec6 f_k = g_k - x_k;
                G_hist.push_back(g_k);
                F_hist.push_back(f_k);

                int h = static_cast<int>(F_hist.size());
                if (h >= 2) {
                    int mk = std::min(h - 1, aa_m);
                    Eigen::MatrixXd dF(6, mk);
                    Eigen::MatrixXd dG(6, mk);
                    for (int j = 0; j < mk; ++j) {
                        dF.col(j) = F_hist[h - 1 - j] - F_hist[h - 2 - j];
                        dG.col(j) = G_hist[h - 1 - j] - G_hist[h - 2 - j];
                    }
                    Eigen::VectorXd theta = dF.colPivHouseholderQr().solve(f_k);
                    Vec6 x_aa = g_k - dG * theta;
                    T = se3Exp(x_aa);
                } else {
                    T = T_next;
                }
            } else {
                T = T_next;
            }

            queryTree(tree, src, tgt, T, matched, sq_dists);
        }

        if (!use_welsch || nu <= nu_min + 1e-12) break;
        nu = std::max(0.5 * nu, nu_min);
    }

    std::vector<int> final_keep = selectTrimmed(sq_dists, n_po);
    double sum_sq = 0.0;
    for (int i : final_keep) sum_sq += sq_dists[i];
    double rmse = std::sqrt(sum_sq / final_keep.size());

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    delete tree;
    annDeallocPts(ann_tgt);
    annClose();

    return {T, total_iters, ms, rmse, xi};
}

std::vector<Vec3> generateSphere(int num_points, double radius) {
    std::vector<Vec3> points;
    srand(42);
    for (int i = 0; i < num_points; ++i) {
        double u = static_cast<double>(rand()) / RAND_MAX;
        double v = static_cast<double>(rand()) / RAND_MAX;
        double theta = u * 2.0 * M_PI;
        double phi = std::acos(2.0 * v - 1.0);
        points.emplace_back(
            radius * std::sin(phi) * std::cos(theta),
            radius * std::sin(phi) * std::sin(theta),
            radius * std::cos(phi)
        );
    }
    return points;
}

int main(int argc, char** argv) {
    if (argc >= 5) {
        std::vector<Vec3> src = loadCloud(argv[1]);
        std::vector<Vec3> tgt = loadCloud(argv[2]);
        std::string out_path = argv[3];
        std::string method = argv[4];
        double xi = (argc >= 6) ? std::stod(argv[5]) : -1.0;

        Result res = runRegistration(src, tgt, method, xi);
        saveResult(out_path, res);
        return 0;
    }

    std::vector<Vec3> tgt = generateSphere(2000, 5.0);
    Mat3 R_gt;
    double angle = 0.25;
    R_gt << std::cos(angle), -std::sin(angle), 0,
            std::sin(angle),  std::cos(angle), 0,
            0,                0,               1;
    Vec3 t_gt(1.2, -0.8, 0.5);

    std::vector<Vec3> src(tgt.size());
    for (size_t i = 0; i < tgt.size(); ++i) {
        src[i] = R_gt * tgt[i] + t_gt;
    }

    for (const std::string& m : {"icp", "tricp", "aa_tricp", "fricp", "trimmed_fricp"}) {
        Result r = runRegistration(src, tgt, m, 0.8);
        std::cout << m << " | iters: " << r.iters
                  << " | time: " << r.time_ms << " ms"
                  << " | rmse: " << r.rmse << "\n";
    }

    return 0;
}