#!/bin/bash
# ==============================================================
# CarbonSched-FL Entrypoint — Role selection via FL_ROLE env var
# ==============================================================
set -e

echo "============================================"
echo " CarbonSched-FL Container"
echo " Role:      ${FL_ROLE}"
echo " Algorithm: ${FL_ALGORITHM}"
echo " Dataset:   ${DATASET}"
echo " Client ID: ${CLIENT_ID}"
echo " Seed:      ${SEED}"
echo "============================================"

if [ "$FL_ROLE" = "server" ]; then
    echo "Starting FL Server..."
    python -m fl_core.server \
        --config "${FL_ALGORITHM}" \
        --dataset "${DATASET}" \
        --seed "${SEED}" \
        --rounds "${NUM_ROUNDS}" \
        --device "cuda" \
        --data-dir "${DATA_DIR}" \
        --output-dir "${OUTPUT_DIR}"

elif [ "$FL_ROLE" = "client" ]; then
    echo "Starting FL Client ${CLIENT_ID}..."
    python -m fl_core.client

else
    echo "ERROR: Unknown FL_ROLE '${FL_ROLE}'"
    echo "  Expected: 'server' or 'client'"
    exit 1
fi
