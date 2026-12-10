FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
WORKDIR /app/src

# JWT_SECRET intentionally NOT baked in -- the app refuses to start without
# one. Pass it at runtime: docker run -e JWT_SECRET=<strong-secret> ...
EXPOSE 5002

CMD ["python", "app.py"]
