# this was partially vibe coded

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from filterpy.kalman import KalmanFilter
from scipy.linalg import pinv
import matplotlib

matplotlib.use('TkAgg')


def rts_smoother(X, P, F, Q):
    """
    Rauch-Tung-Striebel Kalman smoother. Computes the smoothed state and
    covariance, and the lag-1 covariance.
    """
    n, dim_x, _ = P.shape
    x_s = np.copy(X)
    P_s = np.copy(P)
    P_lag1 = np.zeros((n - 1, dim_x, dim_x))

    for k in range(n - 2, -1, -1):
        P_pred = F @ P_s[k] @ F.T + Q
        # Use pseudo-inverse for numerical stability
        C = P_s[k] @ F.T @ pinv(P_pred)
        x_s[k] += C @ (x_s[k + 1] - F @ x_s[k])
        P_s[k] += C @ (P_s[k + 1] - P_pred) @ C.T
        P_lag1[k] = C @ P_s[k + 1]

    return x_s, P_s, P_lag1


def em_autotuner(measurements, n_iter=15):
    """
    EM-based autotuner for Kalman filter noise covariances with
    structural constraints on Q and R.
    """
    dt = 1.0
    dim_x = 7
    dim_z = 4

    F = np.array([
        [1, 0, 0, 0, dt, 0, 0], [0, 1, 0, 0, 0, dt, 0], [0, 0, 1, 0, 0, 0, dt],
        [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1]])
    H = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]])

    Q = np.eye(dim_x) * 0.001
    R = np.eye(dim_z) * 0.01

    kf = KalmanFilter(dim_x=dim_x, dim_z=dim_z)
    kf.F = F
    kf.H = H

    for i in range(n_iter):
        print(f"EM Iteration {i + 1}/{n_iter}")
        kf.x = np.array([measurements[0][0], measurements[0][1], measurements[0][2], measurements[0][3], 0, 0, 0])
        kf.P = np.eye(dim_x) * 500.
        kf.Q = Q
        kf.R = R

        (mu, cov, _, _) = kf.batch_filter(measurements)
        (xs, Ps, P_lag1) = rts_smoother(mu, cov, F, Q)

        # M-step: Update R
        E_xxt_sum = np.sum(Ps + np.einsum('ij,ik->ijk', xs, xs), axis=0)
        z_z_T = np.sum(np.einsum('ij,ik->ijk', measurements, measurements), axis=0)
        z_x_T_HT = np.sum(np.einsum('ij,ik->ijk', measurements, xs), axis=0) @ H.T
        R_full = (z_z_T - z_x_T_HT - z_x_T_HT.T + H @ E_xxt_sum @ H.T) / len(measurements)

        R_diag = np.diag(R_full)
        sigma_xz_sq = (R_diag[0] + R_diag[1]) / 2.0
        sigma_Az_sq = R_diag[2]
        sigma_rz_sq = R_diag[3]
        R = np.diag(np.maximum(1e-9, [sigma_xz_sq, sigma_xz_sq, sigma_Az_sq, sigma_rz_sq]))

        # M-step: Update Q - This is the corrected section
        E_xxt_stack = Ps + np.einsum('ij,ik->ijk', xs, xs)
        E_xt_xtm1_sum = np.sum(P_lag1, axis=0) + np.einsum('ji,jk->ik', xs[1:], xs[:-1])

        term1 = np.sum(E_xxt_stack[1:], axis=0)
        term2 = E_xt_xtm1_sum @ F.T
        term3 = F @ E_xt_xtm1_sum.T
        term4 = F @ np.sum(E_xxt_stack[:-1], axis=0) @ F.T

        Q_full = (term1 - term2 - term3 + term4) / (len(measurements) - 1)

        # Enforce Q structure
        sigma_xs_sq = (Q_full[0, 0] + Q_full[1, 1]) / 2.0
        sigma_As_sq = Q_full[2, 2]
        sigma_rs_sq = Q_full[3, 3]
        sigma_vs_sq = (Q_full[4, 4] + Q_full[5, 5]) / 2.0
        sigma_vAs_sq = Q_full[6, 6]
        sigma_xvs = (Q_full[0, 4] + Q_full[1, 5]) / 2.0
        sigma_AvAs = Q_full[2, 6]

        Q = np.diag(np.maximum(1e-9, [sigma_xs_sq, sigma_xs_sq, sigma_As_sq, sigma_rs_sq, sigma_vs_sq, sigma_vs_sq,
                                      sigma_vAs_sq]))
        Q[0, 4] = Q[4, 0] = Q[1, 5] = Q[5, 1] = sigma_xvs
        Q[2, 6] = Q[6, 2] = sigma_AvAs

    print(Q)
    print(R)
    return Q, R


def main():
    df = pd.read_csv('normalized_detections.csv')
    measurements_norm = df[['x_norm', 'y_norm', 'A_norm', 'r']].values

    Q_tuned, R_tuned = em_autotuner(measurements_norm, n_iter=100)

    print("\n" + "=" * 50)
    print("      Final Tuned Parameter Estimates (EM)")
    print("=" * 50)

    print("\n--- Process Noise Variance (Q diagonal) ---")
    print(f"σ_{{x,s}} (position): {Q_tuned[0, 0]:.6f}")
    print(f"σ_{{A,s}} (area):     {Q_tuned[2, 2]:.6f}")
    print(f"σ_{{r,s}} (ratio):    {Q_tuned[3, 3]:.6f}")
    print(f"σ_{{v,s}} (velocity): {Q_tuned[4, 4]:.6f}")
    print(f"σ_{{vA,s}} (area vel): {Q_tuned[6, 6]:.6f}")

    print("\n--- Process Noise Covariances (Q off-diagonal) ---")
    print(f"σ_{{xv,s}} (pos-vel):  {Q_tuned[0, 4]:.9f}")
    print(f"σ_{{AvA,s}} (area-area_vel): {Q_tuned[2, 6]:.9f}")

    print("\n--- Measurement Noise Variance (R diagonal) ---")
    print(f"σ_{{x,z}} (position): {R_tuned[0, 0]:.6f}")
    print(f"σ_{{A,z}} (area):     {R_tuned[2, 2]:.6f}")
    print(f"σ_{{r,z}} (ratio):    {R_tuned[3, 3]:.6f}")

    print("\n--- Running Kalman Filter with Tuned Parameters ---")
    measurements_test = df[['x', 'y', 'A', 'r']].values

    kf_tuned = KalmanFilter(dim_x=7, dim_z=4)
    kf_tuned.F = np.array([
        [1, 0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1]])
    kf_tuned.H = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]])
    kf_tuned.x = np.array(
        [measurements_test[0][0], measurements_test[0][1], measurements_test[0][2], measurements_test[0][3], 0, 0, 0])
    kf_tuned.P = np.eye(7) * 500.

    predictions, residuals = [], []
    for z in measurements_test:
        w_sq = z[2] * z[3]
        if w_sq < 1: w_sq = 1

        Q_scaled, R_scaled = Q_tuned.copy(), R_tuned.copy()

        q_scale_indices = [0, 1, 2, 4, 5, 6]
        Q_scaled[q_scale_indices, q_scale_indices] *= w_sq
        Q_scaled[0, 4] *= w_sq;
        Q_scaled[4, 0] *= w_sq
        Q_scaled[1, 5] *= w_sq;
        Q_scaled[5, 1] *= w_sq
        Q_scaled[2, 6] *= w_sq;
        Q_scaled[6, 2] *= w_sq

        r_scale_indices = [0, 1, 2]
        R_scaled[r_scale_indices, r_scale_indices] *= w_sq

        kf_tuned.Q, kf_tuned.R = Q_scaled, R_scaled
        kf_tuned.predict()
        kf_tuned.update(z)

        predictions.append(kf_tuned.x.copy())
        residuals.append(kf_tuned.y.copy())

    predictions, residuals = np.array(predictions), np.array(residuals)

    print("\n--- Generating Plots ---")
    plt.style.use('seaborn-v0_8-whitegrid')

    fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
    fig.suptitle('Measured vs. Predicted State (EM-Tuned)', fontsize=16)
    state_labels = ['x', 'y', 'Area', 'Aspect Ratio']
    for i in range(4):
        axes[i].plot(measurements_test[:, i], 'o', markersize=3, alpha=0.7, label='Measured')
        axes[i].plot(predictions[:, i], '-', linewidth=2, label='Predicted')
        axes[i].set_ylabel(state_labels[i]);
        axes[i].legend()
    axes[3].set_xlabel('Time Step')
    plt.tight_layout(rect=[0, 0.03, 1, 0.96]);

    fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
    fig.suptitle('Residuals (EM-Tuned)', fontsize=16)
    for i in range(4):
        axes[i].plot(residuals[:, i], '-', linewidth=1.5)
        axes[i].set_ylabel(f'{state_labels[i]} Residual')
        axes[i].axhline(0, color='k', linestyle='--', linewidth=1)
    axes[3].set_xlabel('Time Step')
    plt.tight_layout(rect=[0, 0.03, 1, 0.96]);
    plt.show()


if __name__ == '__main__':
    main()