# Every `tgs` command, the scaler among them. Build: docker build -t tgs:v1 -f control/Dockerfile .
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE /app/
COPY control/tgs /app/control/tgs
RUN pip install --no-cache-dir /app
WORKDIR /srv
ENTRYPOINT ["tgs"]
