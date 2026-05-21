"""
predict.py
----------
Loads the saved RandomForestClassifier and runs predictions on a handful
of sample Iris flowers, printing the predicted species and the confidence
scores (probability) for each class.
"""

import joblib
import numpy as np
import pandas as pd
import pandas as pd
from sklearn.datasets import load_iris

# ── Load model and class names ────────────────────────────────────────────────
model_path = "model/iris_rf.joblib"
clf = joblib.load(model_path)
print(f"[predict] Model loaded from: {model_path}\n")

iris = load_iris()
class_names = iris.target_names          # ['setosa', 'versicolor', 'virginica']
feature_names = iris.feature_names       # sepal/petal length & width

# ── Sample inputs ─────────────────────────────────────────────────────────────
# Each row: [sepal length (cm), sepal width (cm), petal length (cm), petal width (cm)]
samples = pd.DataFrame([
    [5.1, 3.5, 1.4, 0.2],   # classic setosa
    [6.0, 2.9, 4.5, 1.5],   # typical versicolor
    [6.7, 3.1, 5.6, 2.4],   # typical virginica
], columns=feature_names)

predictions  = clf.predict(samples)
probabilities = clf.predict_proba(samples)

# ── Display results ───────────────────────────────────────────────────────────
header = f"{'Sample':<8} {'Predicted':<14} " + \
         "  ".join(f"{name:<12}" for name in class_names)
print(header)
print("-" * len(header))

for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
    prob_str = "  ".join(f"{p:>12.4f}" for p in probs)
    print(f"{i + 1:<8} {class_names[pred]:<14} {prob_str}")

print()
print("[predict] Columns after 'Predicted' show confidence (0–1) per species.")
