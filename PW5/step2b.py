import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
fs = 1 / (t[1] - t[0])


def spectrum(x, fs):
    n = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, d=1/fs)
    amp = np.abs(X) / n * 2
    pos = f > 0              
    return f[pos], amp[pos]


quiet = Z[t < 60]
f_q, a_q = spectrum(quiet, fs)
f_all, a_all = spectrum(Z, fs)

plt.figure(figsize=(10, 5))
plt.loglog(f_all, a_all, label="whole record", alpha=0.7)
plt.loglog(f_q, a_q, label="quiet part (first 60 s)", alpha=0.7)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (m/s)")
plt.legend()
plt.title("Spectrum of Z (log-log)")
plt.savefig("fig2b_loglog.png", dpi=150)