import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
fs = 1 / (t[1] - t[0])


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


clean = bandpass(Z, fs, 0.5, 10)
removed = Z - clean

plt.figure(figsize=(10, 4))
plt.plot(t, removed * 1000)
plt.xlabel("Time (s)")
plt.ylabel("Removed (mm/s)")
plt.title("Z - clean (what was removed)")
plt.savefig("fig3c_removed.png", dpi=150)