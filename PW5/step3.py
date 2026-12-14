import numpy as np
import pandas as pd

d = pd.read_csv("data/seismogram_A.csv")
Z = d["Z"].to_numpy()

X = np.fft.fft(Z)
Z_back = np.fft.ifft(X).real

print("allclose:", np.allclose(Z_back, Z))
print("max difference:", np.max(np.abs(Z_back - Z)))