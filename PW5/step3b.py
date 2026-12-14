import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
N = d["N"].to_numpy()
E = d["E"].to_numpy()
fs = 1 / (t[1] - t[0])


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0   
    return np.fft.ifft(X).real


Zf = bandpass(Z, fs, 0.5, 10)
Nf = bandpass(N, fs, 0.5, 10)
Ef = bandpass(E, fs, 0.5, 10)

print("max |Z| raw     :", np.max(np.abs(Z)))
print("max |Z| filtered:", np.max(np.abs(Zf)))

plt.figure(figsize=(10, 4))
plt.plot(t, Z * 1000, label="raw", alpha=0.6)
plt.plot(t, Zf * 1000, label="filtered 0.5-10 Hz")
plt.xlabel("Time (s)")
plt.ylabel("Z (mm/s)")
plt.legend()
plt.savefig("fig3b_filtered.png", dpi=150)