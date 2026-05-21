# 🌸 Iris Species Classifier — Docker + scikit-learn

A beginner-friendly machine learning project that trains a **Random Forest
classifier** to predict the species of an Iris flower, then packages the entire
workflow in a Docker container so anyone can reproduce the results in one command.

---

## Project Structure

```
iris-classifier/
├── train.py            # Load data, train model, save to model/iris_rf.joblib
├── predict.py          # Load saved model, predict on sample flowers
├── requirements.txt    # Python dependencies (pinned versions)
├── Dockerfile          # Container definition
├── data/               # CSV snapshots of the train/test split (generated at runtime)
│   ├── train.csv
│   └── test.csv
└── README.md
```

---

## What the Project Does

| Step | Script | Description |
|------|--------|-------------|
| 1 | `train.py` | Loads the built-in Iris dataset (150 samples, 3 species), splits it 80 / 20, trains a `RandomForestClassifier` with 100 trees, prints test accuracy, and saves the model with `joblib`. It also writes the train and test splits to `data/` as CSV files. |
| 2 | `predict.py` | Loads the saved model and runs predictions on 3 hand-crafted sample flowers, printing the predicted species and the probability scores for each of the 3 classes. |

The `Dockerfile` runs both steps in sequence when you start the container.

---

## Prerequisites

| Requirement | Minimum Version |
|-------------|----------------|
| Docker      | 20.x            |

No Python installation is required on the host — everything runs inside the container.

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/iris-classifier.git
cd iris-classifier
```

### 2. Build the Docker image

```bash
docker build -t iris-classifier .
```

The first build downloads the base image and installs dependencies (~1–2 min).
Subsequent builds use Docker's layer cache and are nearly instant.

### 3. Run the container

```bash
docker run --rm iris-classifier
```

The `--rm` flag removes the stopped container automatically after it finishes.

---

## Expected Output

```
[train] Training samples : 120
[train] Test samples     : 30
[train] Test accuracy    : 1.0000 (100.00%)
[train] Model saved to   : model/iris_rf.joblib

[predict] Model loaded from: model/iris_rf.joblib

Sample   Predicted       setosa        versicolor    virginica
-----------------------------------------------------------
1        setosa          1.0000        0.0000        0.0000
2        versicolor      0.0000        0.9300        0.0700
3        virginica       0.0000        0.0500        0.9500

[predict] Columns after 'Predicted' show confidence (0–1) per species.
```

> **Note:** The exact probability values may vary slightly across runs, but the
> predicted species and the 100 % test accuracy should be consistent because the
> random seed is fixed (`random_state=42`).

---

## Inspecting the Data

The `data/` folder is populated when `train.py` runs. Each CSV contains the four
feature columns (`sepal length (cm)`, `sepal width (cm)`, `petal length (cm)`,
`petal width (cm)`) plus a numeric `species` column (0 = setosa, 1 = versicolor,
2 = virginica).

To copy the generated files out of a running container:

```bash
# Run the container and keep it alive
docker run --name iris-run iris-classifier

# Copy the data directory to your host
docker cp iris-run:/app/data ./data

# Clean up
docker rm iris-run
```

---

## Running Locally (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py
python predict.py
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| scikit-learn | 1.4.2 | RandomForestClassifier, dataset, metrics |
| joblib | 1.4.0 | Model serialisation |
| pandas | 2.2.2 | DataFrame handling, CSV export |
| numpy | 1.26.4 | Numerical arrays |

---

## License

MIT — feel free to use this as a starting point for your own projects.
