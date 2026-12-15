#!/bin/bash
# Run the paper's search sweep for one dataset, 5 times, then print the
# comparison with Table 3.
# Settings: K=10, W=5, T=16, nav_L=10, the paper's number of cached pages and L sweep.
#
# Usage: bash ae/search.sh <sift100m|spacev100m|deep100m>

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ $# -eq 1 ] || { echo "Usage: bash ae/search.sh <${DATASETS// /|}>"; exit 1; }
ae_dataset "$1"
REPEATS="${AE_REPEATS:-5}"

INDEX="$(ls "${DS_DIR}"/pageann/*_PageANN.index 2>/dev/null | head -1)"
[ -n "${INDEX}" ] || { echo "No PageANN index in ${DS_DIR}/pageann. Run: bash ae/build.sh ${DS}"; exit 1; }
PREFIX="${INDEX%.index}"
RES_DIR="${DS_DIR}/results"
mkdir -p "${RES_DIR}"
rm -f "${RES_DIR}"/run*.log

for i in $(seq 1 "${REPEATS}"); do
    echo "=== ${DS}: run ${i}/${REPEATS} ==="
    "${BUILD_DIR}/apps/search_disk_index" \
        --data_type "${DATA_TYPE}" --dist_fn l2 \
        --index_path_prefix "${PREFIX}" \
        --query_file "${QUERY}" \
        --gt_file "${PREFIX}_gt.bin" \
        -K 10 -W 5 -T 16 --nav_L 10 \
        --num_pages_to_cache "${CACHE_PAGES}" \
        -L ${L_SWEEP} > "${RES_DIR}/run${i}.log" 2>&1
done

python3 "${REPO_ROOT}/ae/summarize.py" "${DS}" "${RES_DIR}" "${TARGET_L}"
