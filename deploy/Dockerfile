# mikeos-storyteller-cloud on relay 242 (moved off Railway 2026-11-18). Repo root stays nixpacks-clean.
#   docker build -f deploy/Dockerfile -t mikeos-storyteller:latest .
# Caddy: storyteller-api.osmike.com { reverse_proxy mikeos-storyteller:8000 }. DB = mikeos-storyteller-db (postgres:18),
# data on RAID6 /data/mikeos-clouds/storyteller/pg. Secrets in /opt/mikeos-storyteller-cloud/{secrets,db}.env on 242 (not in git).
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "server.http_server:app", "--host", "0.0.0.0", "--port", "8000"]
