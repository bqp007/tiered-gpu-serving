# The scaler, and every other `tgs` command. Build it in the repository's folder: docker build -f scaler/Dockerfile .
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
RUN pip install --no-cache-dir /app
WORKDIR /srv
ENTRYPOINT ["tgs"]
