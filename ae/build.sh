#!/bin/bash
# Build the PageANN index for one dataset with the paper's settings.
# Runs scripts/build_pageann_index.sh: Vamana graph -> page graph -> ground-truth
# remap -> navigation graph. Output goes to $AE_DATA/<dataset>/.
#
# Usage: bash ae/build.sh <sift100m|spacev100m|deep100m>

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ $# -eq 1 ] || { echo "Usage: bash ae/build.sh <${DATASETS// /|}>"; exit 1; }
ae_dataset "$1"

export VAMANA_OUTPUT_DIR="${DS_DIR}/vamana"
export PAGEANN_OUTPUT_DIR="${DS_DIR}/pageann"
export DATA_TYPE DIM N_POINTS VAMANA_R VAMANA_B
export DIST_FN=l2
export BASE_DATA="${BASE}"
export QUERY="${QUERY}"
export ORIG_GT="${GT}"
export VAMANA_L=150
export VAMANA_M="$(ae_build_mem_gb)"
export NAV_R=24 NAV_L=100 NAV_ALPHA=1.2 NAV_THREADS=16
export NAV_SAMPLES_PER_PAGE=1 NAV_SAMPLED_PAGES=0

echo "Building ${DS} (build memory budget ${VAMANA_M} GB) ..."
START=$(date +%s)
bash "${REPO_ROOT}/scripts/build_pageann_index.sh"
echo "Build time for ${DS}: $(( ($(date +%s) - START) / 60 )) minutes"
