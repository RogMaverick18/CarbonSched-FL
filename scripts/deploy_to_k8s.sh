#!/bin/bash
# ==============================================================
# Deploy CarbonSched-FL to Kubernetes
# ==============================================================
set -e

NAMESPACE="cama-fl"

echo "============================================"
echo " Deploying CarbonSched-FL to K8s"
echo "============================================"

# 1. Create namespace (idempotent)
kubectl apply -f k8s_manifests/namespace.yaml

# 2. Apply ConfigMap
echo "Applying ConfigMap..."
kubectl apply -f k8s_manifests/configmap.yaml

# 3. Apply RBAC
echo "Applying RBAC..."
kubectl apply -f k8s_manifests/rbac.yaml

# 4. Generate TLS certificates for webhook
echo "Generating TLS certificates..."
CERT_DIR=$(mktemp -d)
openssl req -x509 -newkey rsa:2048 -keyout ${CERT_DIR}/tls.key \
    -out ${CERT_DIR}/tls.crt -days 365 -nodes \
    -subj "/CN=carbon-scheduler.${NAMESPACE}.svc" \
    -addext "subjectAltName=DNS:carbon-scheduler.${NAMESPACE}.svc,DNS:carbon-scheduler.${NAMESPACE}.svc.cluster.local" \
    2>/dev/null

# Create TLS secret
kubectl create secret tls carbon-scheduler-tls \
    --cert=${CERT_DIR}/tls.crt \
    --key=${CERT_DIR}/tls.key \
    -n ${NAMESPACE} \
    --dry-run=client -o yaml | kubectl apply -f -

# 5. Deploy carbon scheduler
echo "Deploying carbon scheduler..."
kubectl apply -f k8s_manifests/carbon-scheduler-deployment.yaml

# 6. Wait for scheduler to be ready
echo "Waiting for carbon scheduler to be ready..."
kubectl rollout status deployment/carbon-scheduler -n ${NAMESPACE} --timeout=120s

# 7. Apply webhook configuration with CA bundle
echo "Configuring admission webhook..."
CA_BUNDLE=$(cat ${CERT_DIR}/tls.crt | base64 | tr -d '\n')
cat k8s_manifests/scheduler-webhook.yaml | \
    sed "s|# caBundle will be injected.*|caBundle: ${CA_BUNDLE}|" | \
    kubectl apply -f -

# 8. Deploy FL server
echo "Deploying FL server..."
kubectl apply -f k8s_manifests/server-deployment.yaml

# 9. Wait for server
echo "Waiting for FL server to be ready..."
kubectl rollout status deployment/fl-server -n ${NAMESPACE} --timeout=120s

# Cleanup temp certs
rm -rf ${CERT_DIR}

echo ""
echo "============================================"
echo " Deployment Complete"
echo "============================================"
kubectl get all -n ${NAMESPACE}
