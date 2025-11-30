import numpy as np
import pandas as pd
from pykalman import KalmanFilter
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('TkAgg')


# ── 1) Load data ─────────────────────────────────────────────────────
df = pd.read_csv('detections.csv')

# ── 2) Interpolate missing measurements ─────────────────────────────
# Fill NaNs by linear interpolation across each column
# df[['x','y','A','r']] = df[['x','y','A','r']].interpolate(
#     method='linear', limit_direction='both'
# )

# ── 3) Extract & mask measurements ──────────────────────────────────
Z = df[['x','y','A','r']].to_numpy()         # rename to match your cols
#scale = np.asarray([1920, 1080, 1920 * 1080, 1], dtype=float).reshape(-1, 4)
#Z *= scale

# ── 4) Fixed-time-step model (dt = 1/30s) ───────────────────────────
dt_const = 1.0

# Process noise spectral densities for x, y, s (acceleration noise) and r (random walk)
q_acc_x = 0.005   # adjust per-axis as needed
q_acc_y = 0.05    # larger for more vertical motion noise
q_acc_s = 0.01    # for area
q_rnd   = 0.01    # for aspect ratio

# Discrete-time covariance for constant-velocity model (position & velocity)
Q = np.zeros((7,7))

qx3 = (q_acc_x/3) * dt_const**3
qx2 = (q_acc_x/2) * dt_const**2
qx1 = q_acc_x     * dt_const

qy3 = (q_acc_y/3) * dt_const**3
qy2 = (q_acc_y/2) * dt_const**2
qy1 = q_acc_y     * dt_const

qs3 = (q_acc_s/3) * dt_const**3
qs2 = (q_acc_s/2) * dt_const**2
qs1 = q_acc_s     * dt_const

qr  = q_rnd       * dt_const

Q[0,0] = qx3
Q[0,4] = qx2
Q[4,0] = qx2
Q[4,4] = qx1

Q[1,1] = qy3
Q[1,5] = qy2
Q[5,1] = qy2
Q[5,5] = qy1

Q[2,2] = qs3
Q[2,6] = qs2
Q[6,2] = qs2
Q[6,6] = qs1

Q[3,3] = qr

A = np.array([
    [1, 0, 0, 0, dt_const, 0, 0],
    [0, 1, 0, 0, 0, dt_const, 0],
    [0, 0, 1, 0, 0, 0, dt_const],
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 1]
])

# ── 5) Observation model & initial guesses ──────────────────────────
H = np.array([
    [1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
])

R0 = np.eye(4) * 1.0
x0 = np.zeros(7)
P0 = np.eye(7)

# ── 6) Instantiate PyKalman with EM on R only ────────────────────────
kf = KalmanFilter(
    transition_matrices=A,
    observation_matrices=H,
    transition_covariance=Q,
    observation_covariance=R0,
    initial_state_mean=x0,
    initial_state_covariance=P0,
    em_vars=['observation_covariance', 'transition_covariance']
)

# ── 7) Run EM to tune R ──────────────────────────────────────────────
kf = kf.em(Z, n_iter=100)

# ── 8) Smooth or filter your series ──────────────────────────────────
state_means, _ = kf.smooth(Z)                  # final smoothed states
Q_est = kf.transition_covariance
R_est = kf.observation_covariance

# ── 9) Save results ──────────────────────────────────────────────────
print("Estimated Transition Covariance (Q):")
print(Q_est)
print("\nEstimated Observation Covariance (R):")
print(R_est)

# ── 10) Plot raw vs. smoothed measurements (separate subplots) ────
smoothed_states = np.array(state_means)          # (T,7)
raw_meas        = np.array(Z)                    # (T,4)
smoothed_meas   = smoothed_states.dot(H.T)       # (T,4)
time            = np.arange(raw_meas.shape[0])
labels          = ['x', 'y', 'area', 'aspect ratio']

fig, axs = plt.subplots(nrows=len(labels), ncols=1, figsize=(10, 8), sharex=True)
for i, ax in enumerate(axs):
    ax.plot(time, raw_meas[:, i], 'o', markersize=3, alpha=0.6, label='raw')
    ax.plot(time, smoothed_meas[:, i], '-', linewidth=1.5, label='smoothed')
    ax.set_ylabel(labels[i])
    ax.legend(loc='upper right')
    ax.grid(True)
axs[-1].set_xlabel('Frame Index')
plt.tight_layout()

# ── 11) Plot residuals: raw minus smoothed ───────────────────────────
residuals = np.log10(np.abs(raw_meas - smoothed_meas))

fig, axs = plt.subplots(nrows=len(labels), ncols=1, figsize=(10, 8), sharex=True)
for i, ax in enumerate(axs):
    ax.plot(time, residuals[:, i], label=f'residual {labels[i]}')
    ax.axhline(0, linewidth=0.5, linestyle='--')
    ax.set_ylabel(labels[i])
    ax.grid(True)
axs[-1].set_xlabel('Frame Index')
plt.tight_layout()
plt.show()
