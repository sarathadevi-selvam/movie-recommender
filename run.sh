#! /bin/bash

echo "Stopping and removing existing containers..."
docker-compose -f compose.yaml down

echo "Building and running the application..."
docker-compose -f compose.yaml up -d --build

echo "Application is running on http://localhost:9000"