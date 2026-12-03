#!/bin/bash
# ==============================================================
# Teardown CarbonSched-FL Cluster
# ==============================================================
set -e

CLUSTER_NAME="carbonsched-fl"
NAMESPACE="cama-fl"

echo "============================================"
echo " Tearing down CarbonSched-FL"
echo "============================================"

# Delete namespace (removes all resources within)
echo "Deleting namespace ${NAMESPACE}..."
kubectl delete namespace ${NAMESPACE} --ignore-not-found=true

# Delete webhook configuration
echo "Deleting webhook configuration..."
kubectl delete mutatingwebhookconfiguration carbon-scheduler-webhook --ignore-not-found=true

# Delete KinD cluster
echo "Deleting KinD cluster ${CLUSTER_NAME}..."
kind delete cluster --name "${CLUSTER_NAME}"

echo ""
echo "============================================"
echo " Teardown complete"
echo "============================================"
