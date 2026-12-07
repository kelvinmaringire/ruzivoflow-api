#!/bin/sh
echo "Starting application..."

python manage.py migrate --noinput

if [ "$DJANGO_ENV" = "production" ]; then
    echo "Collecting static files..."
    python manage.py collectstatic --noinput
fi

# Single worker, matching the previous daphne process: this box is memory-tight
# and the ML imports (pandas/sklearn/lightgbm) are per-process.
echo "Running Uvicorn (HTTP + WebSocket)..."
exec uvicorn ruzivoflow.asgi:application --host 0.0.0.0 --port 8000
