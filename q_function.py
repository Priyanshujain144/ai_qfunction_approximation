# ===============================
# Gaussian Q-function Approximation Project
# ===============================

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.special import erfc, log_ndtr

# -------------------------------
# 1. Generate Data
# -------------------------------
x = np.linspace(0, 10, 1000)

# MATLAB reference
Q_matlab = 0.5 * erfc(x / np.sqrt(2))

# Log-domain method
Q_log = np.exp(log_ndtr(-x))

# -------------------------------
# 2. Neural Network Model
# -------------------------------
# Training data (log-domain)
y = log_ndtr(-x)

# Normalize input
x_mean = x.mean()
x_std = x.std()
x_norm = (x - x_mean) / x_std

x_tensor = torch.tensor(x_norm.reshape(-1,1), dtype=torch.float32)
y_tensor = torch.tensor(y.reshape(-1,1), dtype=torch.float32)

# Model definition
class QModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.net(x)

model = QModel()

# Training
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

for epoch in range(1500):
    pred = model(x_tensor)
    loss = criterion(pred, y_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Prediction
with torch.no_grad():
    y_pred = model(x_tensor).numpy()

Q_nn = np.exp(y_pred).flatten()

# -------------------------------
# 3. Hybrid Model
# -------------------------------
threshold = 7
Q_hybrid = Q_nn.copy()
Q_hybrid[x > threshold] = Q_log[x > threshold]

# -------------------------------
# 4. Classical Approximations
# -------------------------------

# Rational approximation
phi = (1/np.sqrt(2*np.pi)) * np.exp(-x**2 / 2)
Q_rational = phi / (1 + 0.2316419 * x)

# erfc approximation (paper-based)
def erfc_approx(z):
    return (1/6)*np.exp(-z**2) + \
           (1/3)*np.exp(-4*z**2) + \
           (1/3)*np.exp(-4*z**2/3)

Q_erfc = 0.5 * erfc_approx(x / np.sqrt(2))

# -------------------------------
# 5. Relative Error Calculation
# -------------------------------
error_log = np.abs(Q_matlab - Q_log) / Q_matlab
error_nn = np.abs(Q_matlab - Q_nn) / Q_matlab
error_hybrid = np.abs(Q_matlab - Q_hybrid) / Q_matlab
error_rational = np.abs(Q_matlab - Q_rational) / Q_matlab
error_erfc = np.abs(Q_matlab - Q_erfc) / Q_matlab

# -------------------------------
# 6. Plot Relative Error
# -------------------------------
plt.figure()

plt.plot(x, error_log, label="log_ndtr")
plt.plot(x, error_nn, label="Neural Network")
plt.plot(x, error_hybrid, label="Hybrid Model")
plt.plot(x, error_rational, label="Rational Approx")
plt.plot(x, error_erfc, label="erfc Approx")

plt.yscale("log")
plt.xlabel("x")
plt.ylabel("Relative Error")
plt.title("Relative Error Comparison")
plt.legend()
plt.grid()
plt.savefig("figures/relative_error.png")
plt.show()

# -------------------------------
# 7. BER vs SNR (BPSK)
# -------------------------------
snr_db = np.linspace(0, 12, 100)
snr = 10**(snr_db / 10)
x_snr = np.sqrt(2 * snr)

# MATLAB BER
BER_matlab = 0.5 * erfc(x_snr / np.sqrt(2))

# log-domain BER
BER_log = np.exp(log_ndtr(-x_snr))

# NN BER
x_snr_norm = (x_snr - x_mean) / x_std
with torch.no_grad():
    y_pred_snr = model(torch.tensor(x_snr_norm.reshape(-1,1), dtype=torch.float32)).numpy()

BER_nn = np.exp(y_pred_snr).flatten()

# Hybrid BER
BER_hybrid = BER_nn.copy()
BER_hybrid[x_snr > threshold] = BER_log[x_snr > threshold]

# erfc approx BER
BER_erfc = 0.5 * erfc_approx(x_snr / np.sqrt(2))

# -------------------------------
# 8. BER Plot
# -------------------------------
plt.figure()

plt.semilogy(snr_db, BER_matlab, label="MATLAB")
plt.semilogy(snr_db, BER_log, '--', label="log_ndtr")
plt.semilogy(snr_db, BER_nn, label="Neural Net")
plt.semilogy(snr_db, BER_hybrid, label="Hybrid")
plt.semilogy(snr_db, BER_erfc, label="erfc Approx")

plt.xlabel("SNR (dB)")
plt.ylabel("BER")
plt.title("BER vs SNR (BPSK)")
plt.legend()
plt.grid()
plt.savefig("figures/ber_vs_snr.png")
plt.show()

# -------------------------------
# 9. BER Relative Error
# -------------------------------
error_nn_ber = np.abs(BER_matlab - BER_nn) / BER_matlab
error_hybrid_ber = np.abs(BER_matlab - BER_hybrid) / BER_matlab

plt.figure()

plt.semilogy(snr_db, error_nn_ber, label="NN Error")
plt.semilogy(snr_db, error_hybrid_ber, label="Hybrid Error")

plt.xlabel("SNR (dB)")
plt.ylabel("Relative Error")
plt.title("BER Error Comparison")
plt.legend()
plt.grid()
plt.savefig("figures/ber_error.png")
plt.show()