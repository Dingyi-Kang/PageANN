#!/bin/bash
# Download the exact 100M datasets used in the paper (base, queries, ground truth)
# from Hugging Face into $AE_DATA, and verify their sha256 checksums.
#
# Usage: bash ae/download_datasets.sh [sift100m] [spacev100m] [deep100m]
#        (no argument = all three, about 61 GB)

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

TARGETS="${*:-${DATASETS}}"
mkdir -p "${AE_DATA}"
cd "${AE_DATA}"

wget -q -O SHA256SUMS "${HF_URL}/SHA256SUMS"

for ds in ${TARGETS}; do
    ae_dataset "${ds}"
    mkdir -p "${ds}"
    for f in $(awk -v d="${ds}/" 'index($2, d) == 1 {print $2}' SHA256SUMS); do
        echo "Downloading ${f}"
        wget -c -q --show-progress -O "${f}" "${HF_URL}/${f}"
    done
    echo "Verifying ${ds}"
    grep " ${ds}/" SHA256SUMS | sha256sum -c -
done

echo "Done. Data is in ${AE_DATA}"
