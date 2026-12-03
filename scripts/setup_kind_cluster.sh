#!/bin/bash
# ==============================================================
# Setup KinD Cluster for CarbonSched-FL
# Creates a multi-node cluster with carbon-region labels
# ==============================================================
set -e

CLUSTER_NAME="carbonsched-fl"
CONFIG_FILE="k8s_manifests/kind-cluster-config.yaml"

echo "============================================"
echo " Setting up KinD cluster: ${CLUSTER_NAME}"
echo "============================================"

# Check if kind is installed
if ! command -v kind &> /dev/null; then
    echo "ERROR: 'kind' is not installed."
    echo "Install it: https://kind.sigs.k8s.io/docs/user/quick-start/#installation"
    exit 1
fi

# Check if cluster already exists
if kind get clusters 2>/dev/null | grep -q "${CLUSTER_NAME}"; then
    echo "Cluster '${CLUSTER_NAME}' already exists."
    read -p "Delete and recreate? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        kind delete cluster --name "${CLUSTER_NAME}"
    else
        echo "Using existing cluster."
        exit 0
    fi
fi

# Create cluster
echo "Creating KinD cluster with 1 control-plane + 3 workers..."
kind create cluster --name "${CLUSTER_NAME}" --config "${CONFIG_FILE}"

# Verify nodes
echo ""
echo "Cluster nodes:"
kubectl get nodes --show-labels | grep carbon-region || true

echo ""
echo "Node labels:"
for node in $(kubectl get nodes -o name); do
    labels=$(kubectl get ${node} -o jsonpath='{.metadata.labels.carbon-region}')
    echo "  ${node}: carbon-region=${labels:-none}"
done

# Apply namespace
echo ""
echo "Creating namespace..."
kubectl apply -f k8s_manifests/namespace.yaml

echo ""
echo "============================================"
echo " KinD cluster '${CLUSTER_NAME}' is ready!"
echo "============================================"
