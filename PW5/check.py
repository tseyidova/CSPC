import pandas as pd
df = pd.read_csv("data/seismogram_A.csv")
print(df.head())
print(df.columns.tolist())
print(len(df),"samples")
