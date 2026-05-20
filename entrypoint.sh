#!/bin/sh
echo "Starting application..."

python manage.py migrate --noinput

if [ "$DJANGO_ENV" = "production" ]; then
    echo "Collecting static files..."
    python manage.py collectstatic --noinput
    echo "Running Gunicorn..."
    # Default Gunicorn timeout is 30s; large Wagtail/media uploads exceed it (WORKER TIMEOUT).
    # Override on the host if needed, e.g. GUNICORN_TIMEOUT=3600 docker compose up -d
    GUNICORN_TIMEOUT="${GUNICORN_TIMEOUT:-1200}"
    exec daphne -b 0.0.0.0 -p 8000 ruzivoflow.asgi:application
else
    echo "Running Daphne (HTTP + WebSocket)..."
    exec daphne -b 0.0.0.0 -p 8000 ruzivoflow.asgi:application
fi
