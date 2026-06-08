# Dockerfile
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first (for Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY dashboard/ ./dashboard/

# Create data directory (will be overridden by volume)
RUN mkdir -p /app/data/raw /app/data/processed

# Expose Streamlit port
EXPOSE 8501

# Default command (scheduler mode)
CMD ["python", "src/monitor.py", "--scheduler", "--predictor", "fast"]