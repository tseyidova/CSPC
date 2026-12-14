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


def envelope(x, w):
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


Zf = bandpass(Z, fs, 0.5, 10)
Nf = bandpass(N, fs, 0.5, 10)
Ef = bandpass(E, fs, 0.5, 10)
H = np.sqrt(Nf**2 + Ef**2)          

w = int(0.5 * fs)                    
print("window =", w, "samples")

envZ = envelope(Zf, w)
envH = envelope(H, w)

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
ax[0].plot(t, Zf * 1000, alpha=0.5)
ax[0].plot(t, envZ * 1000, color="red")
ax[0].set_ylabel("Z (mm/s)")
ax[1].plot(t, H * 1000, alpha=0.5)
ax[1].plot(t, envH * 1000, color="red")
ax[1].set_ylabel("Horizontal (mm/s)")
ax[1].set_xlabel("Time (s)")
fig.tight_layout()
plt.savefig("fig4_envelopes.png", dpi=150)

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.plot(t, envelope(Zf, int(0.05 * fs)) * 1000, label="0.05 s", alpha=0.6)
ax.plot(t, envelope(Zf, int(0.5 * fs)) * 1000, label="0.5 s", linewidth=2)
ax.plot(t, envelope(Zf, int(5 * fs)) * 1000, label="5 s", linewidth=2)
ax.set_xlim(90, 200)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Envelope of Z (mm/s)")
ax.legend()
fig.tight_layout()
plt.savefig("fig4b_windows.png", dpi=150)