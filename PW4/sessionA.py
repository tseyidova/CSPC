import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score, accuracy_score,
    confusion_matrix, precision_score, recall_score, f1_score,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
os.makedirs("results", exist_ok=True)

K_CHOSEN = 5
DEPTH_CHOSEN = 5


def adjusted_r2(r2, n_rows, n_features):
    return 1 - (1 - r2) * (n_rows - 1) / (n_rows - n_features - 1)


print("--- A2. Cleaning ---")
df = pd.read_csv("data/concrete.csv")
print("Duplicate rows count:", df.duplicated().sum())
print("Missing values per column:\n", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns=["strength"])
y = df["strength"]
print("Rows after cleaning:", len(df))
print("\nDataset description:\n", df.describe().T)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X["cement"], y, alpha=0.5, color="blue")
axes[0].set_xlabel("Cement (kg/m^3)")
axes[0].set_ylabel("Strength (MPa)")
axes[0].set_title("Strength vs Cement")
axes[1].scatter(X["age"], y, alpha=0.5, color="green")
axes[1].set_xlabel("Age (days)")
axes[1].set_ylabel("Strength (MPa)")
axes[1].set_title("Strength vs Age")
fig.tight_layout()
fig.savefig("results/strength_plots.png", dpi=150)
plt.close(fig)

print("\n--- A3. Split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train set size: {X_train.shape[0]} rows")
print(f"Test set size: {X_test.shape[0]} rows")

print("\n--- A4. Linear Regression ---")
lr = LinearRegression(fit_intercept=True)
lr.fit(X_train, y_train)
y_train_pred = lr.predict(X_train)
y_test_pred = lr.predict(X_test)
n = X_train.shape[0]
p = X_train.shape[1]
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_adj_r2 = adjusted_r2(train_r2, n, p)
print(f"Intercept: {lr.intercept_:.4f}")
for name, coef in zip(X.columns, lr.coef_):
    print(f"  {name:<13} {coef:+.5f}")
print(f"Train RMSE: {train_rmse:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test MAE: {test_mae:.4f}")
print(f"Train R2: {train_r2:.4f}")
print(f"Train Adjusted R2: {train_adj_r2:.4f}")
print(f"Test R2: {test_r2:.4f}")

residuals = y_test - y_test_pred
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(X_test["age"], residuals, alpha=0.6)
ax.axhline(0, color="red", linestyle="--")
ax.set_xscale("log")
ax.set_xlabel("Age (days, log scale)")
ax.set_ylabel("Residual (true - predicted strength, MPa)")
ax.set_title("Linear regression: test residuals vs age")
fig.tight_layout()
fig.savefig("results/residuals_age.png", dpi=150)
plt.close(fig)

print("\n--- A5. Polynomial Regression (Degrees 1 to 4) ---")
print(f"{'Degree':<8} | {'Features (p)':<12} | {'Train RMSE':<12} | {'Test RMSE':<12} | {'Train R2':<10} | {'Train Adj R2':<12} | {'Test R2':<10}")
print("-" * 92)
for degree in [1, 2, 3, 4]:
    poly_pipe = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )
    poly_pipe.fit(X_train, y_train)
    y_tr_pred = poly_pipe.predict(X_train)
    y_te_pred = poly_pipe.predict(X_test)
    tr_rmse = np.sqrt(mean_squared_error(y_train, y_tr_pred))
    te_rmse = np.sqrt(mean_squared_error(y_test, y_te_pred))
    tr_r2 = r2_score(y_train, y_tr_pred)
    te_r2 = r2_score(y_test, y_te_pred)
    p_feat = poly_pipe[0].n_output_features_
    tr_adj_r2 = adjusted_r2(tr_r2, n, p_feat)
    print(f"{degree:<8} | {p_feat:<12} | {tr_rmse:<12.4f} | {te_rmse:<12.4f} | {tr_r2:<10.4f} | {tr_adj_r2:<12.4f} | {te_r2:<10.4f}")

print("\n--- A6. Classification split ---")
y_class = (df["strength"] >= 40).astype(int)
print(y_class.value_counts(normalize=True).round(3))
Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

print("\n--- A6. KNN Classification Sweep ---")
k_values = [1, 3, 5, 7, 15, 25, 51, 101]
knn_train_acc = []
knn_test_acc = []
for k in k_values:
    knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn_pipe.fit(Xc_train, c_train)
    tr_acc = accuracy_score(c_train, knn_pipe.predict(Xc_train))
    te_acc = accuracy_score(c_test, knn_pipe.predict(Xc_test))
    knn_train_acc.append(tr_acc)
    knn_test_acc.append(te_acc)
    print(f"K = {k:<3} | Train Accuracy: {tr_acc:.4f} | Test Accuracy: {te_acc:.4f}")

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(k_values, knn_train_acc, marker="o", label="Train")
ax.plot(k_values, knn_test_acc, marker="o", label="Test")
ax.set_xscale("log")
ax.set_xlabel("K (log scale)")
ax.set_ylabel("Accuracy")
ax.set_title("KNN accuracy vs K")
ax.legend()
fig.tight_layout()
fig.savefig("results/knn_sweep.png", dpi=150)
plt.close(fig)

print(f"\n--- A6. KNN with and without scaler (K={K_CHOSEN}) ---")
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOSEN))
knn_scaled.fit(Xc_train, c_train)
knn_raw = KNeighborsClassifier(n_neighbors=K_CHOSEN)
knn_raw.fit(Xc_train, c_train)
print(f"With scaler:    test accuracy {accuracy_score(c_test, knn_scaled.predict(Xc_test)):.4f}")
print(f"Without scaler: test accuracy {accuracy_score(c_test, knn_raw.predict(Xc_test)):.4f}")

print(f"\n--- A6. KNN (K={K_CHOSEN}) on five different splits ---")
split_acc = []
for seed in range(5):
    Xs_train, Xs_test, cs_train, cs_test = train_test_split(
        X, y_class, test_size=0.2, random_state=seed, stratify=y_class
    )
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOSEN))
    model.fit(Xs_train, cs_train)
    acc = accuracy_score(cs_test, model.predict(Xs_test))
    split_acc.append(acc)
    print(f"random_state = {seed} | Test Accuracy: {acc:.4f}")
print(f"Mean: {np.mean(split_acc):.4f} | Std: {np.std(split_acc, ddof=1):.4f} | Min: {min(split_acc):.4f} | Max: {max(split_acc):.4f}")

print("\n--- A6. Decision Tree Depth Sweep ---")
depth_values = [1, 2, 3, 4, 5, 6, 8, None]
tree_train_acc = []
tree_test_acc = []
for depth in depth_values:
    dt = DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=0)
    dt.fit(Xc_train, c_train)
    tr_acc = accuracy_score(c_train, dt.predict(Xc_train))
    te_acc = accuracy_score(c_test, dt.predict(Xc_test))
    tree_train_acc.append(tr_acc)
    tree_test_acc.append(te_acc)
    print(f"Max Depth = {str(depth):<4} | Leaves: {dt.get_n_leaves():<4} | Train Acc: {tr_acc:.4f} | Test Acc: {te_acc:.4f}")

fig, ax = plt.subplots(figsize=(7, 5))
positions = range(len(depth_values))
ax.plot(positions, tree_train_acc, marker="o", label="Train")
ax.plot(positions, tree_test_acc, marker="o", label="Test")
ax.set_xticks(list(positions))
ax.set_xticklabels([str(d) for d in depth_values])
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision tree accuracy vs depth")
ax.legend()
fig.tight_layout()
fig.savefig("results/tree_sweep.png", dpi=150)
plt.close(fig)

best_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOSEN))
best_knn.fit(Xc_train, c_train)
knn_pred = best_knn.predict(Xc_test)
best_tree = DecisionTreeClassifier(criterion="entropy", max_depth=DEPTH_CHOSEN, random_state=0)
best_tree.fit(Xc_train, c_train)
tree_pred = best_tree.predict(Xc_test)

print(f"\nTop two levels of the chosen tree (depth {DEPTH_CHOSEN}):")
print(export_text(best_tree, feature_names=list(X.columns), max_depth=2))

print("\n--- A7. Metrics for Chosen Models ---")
knn_name = f"KNN (K={K_CHOSEN})"
tree_name = f"Decision Tree (Depth={DEPTH_CHOSEN})"
rows = []
for name, y_p in [(knn_name, knn_pred), (tree_name, tree_pred)]:
    tn, fp, fn, tp = confusion_matrix(c_test, y_p).ravel()
    acc = accuracy_score(c_test, y_p)
    prec = precision_score(c_test, y_p)
    rec = recall_score(c_test, y_p)
    f1 = f1_score(c_test, y_p)
    rows.append({
        "Model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1,
    })
    print(f"{name} -> TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
metrics_df = pd.DataFrame(rows)
metrics_df.to_csv("results/A_metrics.csv", index=False)
print("\nSaved metrics to results/A_metrics.csv")

print(f"\n--- A7. Threshold table for {tree_name} ---")
proba = best_tree.predict_proba(Xc_test)[:, 1]
threshold_rows = []
for t in [0.3, 0.5, 0.7, 0.9]:
    pred_t = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, pred_t).ravel()
    prec = precision_score(c_test, pred_t, zero_division=0)
    rec = recall_score(c_test, pred_t, zero_division=0)
    threshold_rows.append({
        "Threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": prec, "Recall": rec,
    })
threshold_df = pd.DataFrame(threshold_rows)
print(threshold_df.round(4).to_string(index=False))
threshold_df.to_csv("results/A_thresholds.csv", index=False)

print("\n--- A8. Feature Importances ---")
std_lr = make_pipeline(StandardScaler(), LinearRegression())
std_lr.fit(X_train, y_train)
std_coefs = std_lr[-1].coef_
perm_knn = permutation_importance(
    best_knn, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)
perm_tree = permutation_importance(
    best_tree, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)
imp_df = pd.DataFrame({
    "Feature": X.columns,
    "Raw_Coef": lr.coef_,
    "Std_Coef": std_coefs,
    "Tree_Importance": best_tree.feature_importances_,
    "Perm_KNN": perm_knn.importances_mean,
    "Perm_Tree": perm_tree.importances_mean,
})
print(imp_df.round(4).to_string(index=False))
imp_df.to_csv("results/A_importances.csv", index=False)

print("\nRanking by |raw coef|:", list(imp_df.reindex(imp_df["Raw_Coef"].abs().sort_values(ascending=False).index)["Feature"]))
print("Ranking by |std coef|:", list(imp_df.reindex(imp_df["Std_Coef"].abs().sort_values(ascending=False).index)["Feature"]))
print("Ranking by tree importance:", list(imp_df.sort_values("Tree_Importance", ascending=False)["Feature"]))
print("Ranking by permutation (KNN):", list(imp_df.sort_values("Perm_KNN", ascending=False)["Feature"]))

plot_df = pd.DataFrame({
    "Std coef (abs, normalised)": imp_df["Std_Coef"].abs() / imp_df["Std_Coef"].abs().sum(),
    "Tree importance": imp_df["Tree_Importance"],
    "Permutation KNN (normalised)": imp_df["Perm_KNN"].clip(lower=0) / imp_df["Perm_KNN"].clip(lower=0).sum(),
})
plot_df.index = imp_df["Feature"]
ax = plot_df.plot(kind="bar", figsize=(10, 5))
ax.set_ylabel("Relative importance")
ax.set_title("Feature importance: three views")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("results/importances.png", dpi=150)
plt.close()

print("\n--- Bonus. Physics-based features ---")
bonus_train = X_train.copy()
bonus_test = X_test.copy()
bonus_train["age"] = np.log(bonus_train["age"])
bonus_test["age"] = np.log(bonus_test["age"])
lr_log = LinearRegression().fit(bonus_train, y_train)
r2_log = r2_score(y_test, lr_log.predict(bonus_test))
print(f"log(age) only: features = {bonus_train.shape[1]}, test R2 = {r2_log:.4f}")

for frame in (bonus_train, bonus_test):
    frame["wb"] = frame["water"] / (frame["cement"] + frame["slag"] + frame["ash"])
    frame.drop(columns=["water"], inplace=True)
lr_phys = LinearRegression().fit(bonus_train, y_train)
r2_phys = r2_score(y_test, lr_phys.predict(bonus_test))
print(f"log(age) and w/b: features = {bonus_train.shape[1]}, test R2 = {r2_phys:.4f}")