"""Train the password strength model.

Steps: load -> clean (NaN / garbage) -> feature extraction -> compare models
-> pick best -> evaluate on held-out test set -> save model + report.
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from features import FEATURE_NAMES, extract_features, rule_label

LABELS = {0: "Weak", 1: "Medium", 2: "Strong"}
report = {}

# ---------- 1. LOAD ----------
# The CSV has some rows where the password itself contains commas, so
# pd.read_csv skips them. We split on the LAST comma instead.
rows = []
with open("data/data.csv", encoding="utf-8", errors="replace") as f:
    next(f)  # header
    for line in f:
        pwd, _, strength = line.rstrip("\r\n").rpartition(",")
        rows.append((pwd, strength))
df = pd.DataFrame(rows, columns=["password", "strength"])
report["raw_rows"] = len(df)
print("Raw rows:", len(df))

# ---------- 2. CLEAN ----------
# (a) NaN / empty
df = df.replace("", pd.NA).dropna()
report["after_nan_removal"] = len(df)
# (b) label must be 0/1/2
df = df[df["strength"].isin(["0", "1", "2"])].copy()
df["strength"] = df["strength"].astype(int)
# (c) garbage: leaked rows (emails, IPs, comma-split lines), control chars, non-ASCII
before = len(df)
df = df[~df["password"].str.contains(",", regex=False)]
df = df[df["password"].str.fullmatch(r"[\x21-\x7E]+")]  # printable ASCII, no spaces
report["garbage_removed"] = before - len(df)
# (d) duplicates
before = len(df)
df = df.drop_duplicates(subset="password")
report["duplicates_removed"] = before - len(df)
report["clean_rows"] = len(df)
report["class_distribution"] = {LABELS[k]: int(v) for k, v in df["strength"].value_counts().sort_index().items()}
print("Clean rows:", len(df), report["class_distribution"])

# ---------- 2a. AUGMENT ----------
# The real data is mostly lowercase+digits. Add synthetic passwords with every
# mix of character types and lengths 1-30 so the model sees all combinations.
import random, string
random.seed(42)
POOLS = [string.ascii_lowercase, string.ascii_uppercase, string.digits, "!@#$%^&*()-_=+[]{};:,.?/~"]
synthetic = []
for _ in range(150000):
    pools = random.sample(POOLS, random.randint(1, 4))
    n = random.randint(1, 30)
    chars = "".join(random.choice(random.choice(pools)) for _ in range(n))
    if "," not in chars:
        synthetic.append(chars)
report["synthetic_added"] = len(synthetic)
df = pd.concat([df, pd.DataFrame({"password": synthetic, "strength": 0})], ignore_index=True)
df = df.drop_duplicates(subset="password")
print("Added synthetic passwords:", len(synthetic), "-> total", len(df))

# ---------- 2b. RE-LABEL ----------
# Original labels depend on length only (checked: a 3-rule tree gets 100%).
# Rebuild the target from length + uppercase/lowercase/number/special.
df["original_strength"] = df["strength"]  # (synthetic rows carry a dummy 0)
df["strength"] = df["password"].map(rule_label)
real = df.iloc[: report["clean_rows"]]
report["agreement_with_original_labels"] = round(float((real["strength"] == real["original_strength"]).mean()), 4)
report["class_distribution"] = {LABELS[k]: int(v) for k, v in df["strength"].value_counts().sort_index().items()}
print("After relabel:", report["class_distribution"], "agreement with original:", report["agreement_with_original_labels"])

# ---------- 3. FEATURE EXTRACTION ----------
X = pd.DataFrame([extract_features(p) for p in df["password"]], columns=FEATURE_NAMES)
y = df["strength"].values

# ---------- 4. SPLIT ----------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
report["train_size"], report["test_size"] = len(X_tr), len(X_te)

# ---------- 5. MODEL COMPARISON ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=None, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=None, n_jobs=-1, random_state=42),
}
scores = {}
for name, m in models.items():
    t = time.time()
    m.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, m.predict(X_te))
    scores[name] = {"accuracy": round(acc, 5), "train_seconds": round(time.time() - t, 1)}
    print(name, scores[name])
report["model_comparison"] = scores

# ---------- 6. SELECT BEST (Decision Tree preferred when tied: simpler & faster) ----------
best_name = max(scores, key=lambda n: (scores[n]["accuracy"], n == "Decision Tree"))
best = models[best_name]
report["selected_model"] = best_name

# ---------- 7. TEST / EVALUATE ----------
pred = best.predict(X_te)
report["test_accuracy"] = round(accuracy_score(y_te, pred), 5)
report["classification_report"] = classification_report(
    y_te, pred, target_names=list(LABELS.values()), output_dict=True)
print(classification_report(y_te, pred, target_names=list(LABELS.values())))

cm = confusion_matrix(y_te, pred)
ConfusionMatrixDisplay(cm, display_labels=list(LABELS.values())).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("model/confusion_matrix.png", dpi=130, bbox_inches="tight")
plt.close()

imp = pd.Series(getattr(best, "feature_importances_", [0] * 5), index=FEATURE_NAMES).sort_values()
imp.plot.barh(color="#6c63ff"); plt.title("Feature importance"); plt.tight_layout()
plt.savefig("model/feature_importance.png", dpi=130); plt.close()
report["feature_importance"] = {k: round(float(v), 4) for k, v in imp.items()}

# ---------- 8. SAVE ----------
joblib.dump(best, "model/password_model.joblib")
json.dump(report, open("model/report.json", "w"), indent=2)
print("Saved model/password_model.joblib")
