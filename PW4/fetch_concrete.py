import os
from ucimlrepo import fetch_ucirepo

os.makedirs("data", exist_ok=True)

concrete = fetch_ucirepo(id=165)
X = concrete.data.features.copy()
y = concrete.data.targets

X.columns = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]
y = y.iloc[:, 0].rename("strength")

df = X.assign(strength=y)
df.to_csv("data/concrete.csv", index=False)

print("Concrete data successfully downloaded and saved to data/concrete.csv.")
print(concrete.metadata)
print(concrete.variables)
print(list(zip(concrete.data.features.columns, X.columns)))