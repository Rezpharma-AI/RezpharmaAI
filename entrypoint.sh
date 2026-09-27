#!/bin/bash
set -e

mkdir -p database

if [ ! -f database/rezpharma.db ]; then
    echo "DB not found. Downloading from release..."
    wget -q -O database/rezpharma.zip "$DB_DOWNLOAD_URL"
    echo "Extracting..."
    unzip -q database/rezpharma.zip -d database/
    rm -f database/rezpharma.zip
    echo "DB ready."
else
    echo "DB already present on volume."
fi

echo "Starting uvicorn on port ${PORT:-8000}"
exec uvicorn api_server:app --host 0.0.0.0 --port "${PORT:-8000}"
