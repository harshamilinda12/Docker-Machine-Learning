"""
train.py
--------
Loads the Iris dataset, splits it 80/20, trains a RandomForestClassifier,
prints test accuracy, saves the model with joblib, and writes train/test
CSVs to data/.
"""

import os
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ── 1. Load dataset ──────────────────────────────────────────────────────────
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")

# ── 2. Train / test split (80 / 20) ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── 3. Save splits to data/ ──────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)

train_df = X_train.copy()
train_df["species"] = y_train.values
train_df.to_csv("data/train.csv", index=False)

test_df = X_test.copy()
test_df["species"] = y_test.values
test_df.to_csv("data/test.csv", index=False)

print(f"[train] Training samples : {len(X_train)}")
print(f"[train] Test samples     : {len(X_test)}")

# ── 4. Train model ───────────────────────────────────────────────────────────
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# ── 5. Evaluate ──────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"[train] Test accuracy    : {accuracy:.4f} ({accuracy * 100:.2f}%)")

# ── 6. Persist model ─────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
model_path = "model/iris_rf.joblib"
joblib.dump(clf, model_path)
print(f"[train] Model saved to   : {model_path}")
