# Multi-stage production build for HyperBench AI
# Stage 1: Build React Vite Frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python Backend & Unified Production Server
FROM python:3.10-slim AS runner
WORKDIR /app

# Install system dependencies for C-extensions and boosting libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application
COPY backend /app/backend
COPY data /app/data
COPY models /app/models

# Copy built frontend assets from Stage 1 into backend static location
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

# Initialize data and database seeds
ENV PYTHONPATH=/app/backend
ENV LOKY_MAX_CPU_COUNT=4
RUN python -c "import sys; sys.path.insert(0, 'backend'); from app.ml.init_data import *; from app.ml.seed_benchmarks import seed_all; seed_all()"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
