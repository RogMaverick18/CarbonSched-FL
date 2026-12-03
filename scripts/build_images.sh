#!/bin/bash
# ==============================================================
# Build Docker Images for CarbonSched-FL
# ==============================================================
set -e

CLUSTER_NAME="carbonsched-fl"

echo "============================================"
echo " Building Docker Images"
echo "============================================"

# Build FL client/server image
echo "Building FL image (CUDA)..."
docker build -f docker/Dockerfile.fl -t carbonsched-fl:latest .

# Build scheduler webhook image
echo "Building scheduler image..."
docker build -f docker/Dockerfile.scheduler -t carbonsched-scheduler:latest .

# Load images into KinD cluster
echo ""
echo "Loading images into KinD cluster..."
kind load docker-image carbonsched-fl:latest --name "${CLUSTER_NAME}"
kind load docker-image carbonsched-scheduler:latest --name "${CLUSTER_NAME}"

echo ""
echo "============================================"
echo " Docker images built and loaded into KinD"
echo "============================================"
docker images | grep carbonsched
