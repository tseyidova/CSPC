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
w = int(0.5 * fs)
envZ = envelope(Zf, w)

level = 0.05 * np.max(envZ)
iP = np.argmax(envZ > level)
tP = t[iP]

print("max of Z envelope:", np.max(envZ))
print("5 % level        :", level)
print("index iP         :", iP)
print("tP               :", tP, "s")

Nf = bandpass(N, fs, 0.5, 10)
Ef = bandpass(E, fs, 0.5, 10)
H = np.sqrt(Nf**2 + Ef**2)
envH = envelope(H, w)

levelS = 0.10 * np.max(envH)
after = t > tP + 2                     
iS = np.argmax((envH > levelS) & after)
tS = t[iS]

print("max of horizontal envelope:", np.max(envH))
print("10 % level                :", levelS)
print("index iS                  :", iS)
print("tS                        :", tS, "s")
print("tS - tP                   :", tS - tP, "s")


fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Zf, Nf, Ef], ["Z", "N", "E"]):
    a.plot(t, x * 1000)
    a.axvline(tP, color="green", linestyle="--", label="tP")
    a.axvline(tS, color="red", linestyle="--", label="tS")
    a.set_ylabel(name + " (mm/s)")
ax[0].legend()
ax[2].set_xlabel("Time (s)")
fig.tight_layout()
plt.savefig("fig5_arrivals.png", dpi=150)