FROM python:3.11-slim

WORKDIR /app

# System deps for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    fastapi "uvicorn[standard]"

# App code
COPY . .

# Persistent dirs
RUN mkdir -p logs runs/events config

EXPOSE 8080

# Headless web + DB mode by default.
# Override via docker-compose environment or CMD.
CMD ["python", "main.py", \
     "--source", "0", \
     "--model", "models/best.pt", \
     "--web", "--db", "--no-show", "--loop"]
