import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("data/seismogram_A.csv")

t=df["time_s"].to_numpy()
Z=df["Z"].to_numpy()
N=df["N"].to_numpy()
E=df["E"].to_numpy()

fs=1/(t[1]-t[0])

print("fs: ",fs,"Hz")
print("Duration: ", t[-1]-t[0], "s")
print("MAX |Z|: ", np.max(np.abs(Z)))

fig, ax=plt.subplots(3, 1,sharex=True)
ax[0].plot(t, Z * 1000)
ax[0].set_ylabel("Z (mm/s)")

ax[1].plot(t, N * 1000)
ax[1].set_ylabel("N (mm/s)")

ax[2].plot(t, E * 1000)
ax[2].set_ylabel("E (mm/s)")
ax[2].set_xlabel("Time (s)")

fig.tight_layout()
plt.savefig("fig1_channels.png", dpi=150)


mask = t < 60

plt.figure(figsize=(10, 4))
plt.plot(t[mask], Z[mask] * 1000)
plt.xlabel("Time (s)")
plt.ylabel("Z (mm/s)")
plt.title("First 60 s of Z")
plt.savefig("fig1b_zoom.png", dpi=150)
