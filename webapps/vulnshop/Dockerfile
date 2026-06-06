# Intentionally-vulnerable test app (research only). Initializes its SQLite DB at start.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .

EXPOSE 80
# init the DB, then serve with gunicorn (init_db runs once at container start)
CMD ["sh", "-c", "python -c 'import app; app.init_db()' && gunicorn -b 0.0.0.0:80 -w 2 app:app"]
