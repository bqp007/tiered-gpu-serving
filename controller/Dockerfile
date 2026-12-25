# Every `tgs` command, the scaler among them. Build: docker build -t tgs:v1 -f controller/Dockerfile .
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE /app/
COPY controller/tgs /app/controller/tgs
RUN pip install --no-cache-dir /app
WORKDIR /srv
ENTRYPOINT ["tgs"]
