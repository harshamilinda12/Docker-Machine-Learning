# ── Base image ────────────────────────────────────────────────────────────────
# Use a slim Python 3.11 image to keep the final image small
FROM python:3.11-slim

# ── Working directory inside the container ────────────────────────────────────
WORKDIR /app

# ── Install dependencies first (Docker layer-cache friendly) ──────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ─────────────────────────────────────────────────────
COPY train.py .
COPY predict.py .

# ── Default command: train then predict ──────────────────────────────────────
# Using shell form so both commands run in sequence and the container exits
# only after predict.py completes.
CMD python train.py && python predict.py
