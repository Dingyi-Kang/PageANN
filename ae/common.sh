#!/bin/bash
# Shared settings for the FAST '27 artifact evaluation scripts.
# The only setting a reviewer needs is AE_DATA: a directory on an NVMe SSD
# with about 280 GB free (data + indexes for all three datasets).

AE_DATA="${AE_DATA:-$HOME/pageann_ae}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
HF_URL="https://huggingface.co/datasets/Dingy-Kang/PageANN-100M-datasets/resolve/main"
DATASETS="sift100m spacev100m deep100m"

# ae_dataset <name>: set the paper settings for one dataset (Table 3, ~40% memory budget).
ae_dataset() {
    DS="$1"
    DS_DIR="${AE_DATA}/${DS}"
    GT="${DS_DIR}/gt.K100.bin"
    N_POINTS=100000000
    case "${DS}" in
        sift100m)
            DATA_TYPE=uint8; DIM=128; BASE="${DS_DIR}/base.100M.u8bin"; QUERY="${DS_DIR}/query.10K.u8bin"
            VAMANA_R=25; VAMANA_B=2.2; CACHE_PAGES=440000; TARGET_L=68
            L_SWEEP="28 33 38 43 48 53 58 63 68 73 78 83 88 93 98 103 108 113 118 123" ;;
        spacev100m)
            DATA_TYPE=int8; DIM=100; BASE="${DS_DIR}/base.100M.i8bin"; QUERY="${DS_DIR}/query.i8bin"
            VAMANA_R=26; VAMANA_B=2.0; CACHE_PAGES=270000; TARGET_L=50
            L_SWEEP="13 17 21 25 29 34 38 42 46 50 51 54 58 62 66 70 75 79 83 87 91" ;;
        deep100m)
            DATA_TYPE=float; DIM=96; BASE="${DS_DIR}/base.100M.fbin"; QUERY="${DS_DIR}/query.10K.fbin"
            VAMANA_R=31; VAMANA_B=5.9; CACHE_PAGES=910000; TARGET_L=38
            L_SWEEP="10 15 19 24 29 34 37 38 43 48 53 57 62 67 72 76 81 86 91 95 100" ;;
        *)
            echo "Unknown dataset '${DS}'. Use one of: ${DATASETS}"; exit 1 ;;
    esac
}

# Build-time memory budget (GB) for build_vamana_disk_index: 75% of physical RAM,
# capped at 48. Override with AE_BUILD_MEM_GB.
ae_build_mem_gb() {
    if [ -n "${AE_BUILD_MEM_GB:-}" ]; then echo "${AE_BUILD_MEM_GB}"; return; fi
    local total_gb
    total_gb=$(awk '/MemTotal/ {print int($2/1024/1024)}' /proc/meminfo)
    local m=$(( total_gb * 3 / 4 ))
    [ "${m}" -gt 48 ] && m=48
    echo "${m}"
}
