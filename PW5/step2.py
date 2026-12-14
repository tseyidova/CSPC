import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
fs = 1 / (t[1] - t[0])
n = len(Z)

X = np.fft.fft(Z)
amp = np.abs(X) / n * 2

print("type of X:", X.dtype)
print("length of X:", len(X))
print("first 3 values of X:", X[:3])

plt.figure(figsize=(10, 4))
plt.plot(amp)
plt.xlabel("Index of the array")
plt.ylabel("Amplitude (m/s)")
plt.title("FFT of Z against index")
plt.savefig("fig2a_index.png", dpi=150)

f = np.fft.fftfreq(n, d=1/fs)

print("first 5 frequencies:", f[:5])
print("frequency around the middle:", f[n//2 - 2 : n//2 + 2])
print("last 3 frequencies:", f[-3:])

plt.figure(figsize=(10, 4))
plt.plot(f, amp)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (m/s)")
plt.title("FFT of Z against frequency")
plt.savefig("fig2a_freq.png", dpi=150)