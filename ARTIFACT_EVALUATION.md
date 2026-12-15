# Artifact Evaluation: PageANN (FAST '27)

This guide is for the FAST '27 artifact evaluation of **"PageANN: Scalable I/O-Efficient Disk-Based Approximate Nearest Neighbor Search with Page-Aligned Graph"**. It reproduces PageANN's results in Table 3 of the paper: throughput, latency and mean I/Os at Recall@10 = 0.9 on three 100M-scale datasets with a memory budget of about 40% of the dataset size.

**Availability:** the artifact is the tag `pageann-fast27` of https://github.com/Dingyi-Kang/PageANN, archived on Zenodo: [doi:10.5281/zenodo.25219686](https://doi.org/10.5281/zenodo.25219686). The datasets are on [Hugging Face](https://huggingface.co/datasets/Dingy-Kang/PageANN-100M-datasets).

## Claims

| # | Claim | How to check |
|---|---|---|
| C1 | PageANN builds and searches SIFT1M end to end. At L = 40 it reaches Recall@10 ≈ 99.2% with about 22 mean I/Os per query (each I/O reads one 4 KB page, which is one complete graph node); raising L trades more I/Os for higher recall. | Getting Started (about 10 minutes) |
| C2 | On SIFT100M, SPACEV100M and DEEP100M, PageANN's mean I/Os per query match Table 3 within about 5%, at a similar Recall@10. | Detailed Instructions, E0 to E2 |

Mean I/Os depend only on the index and the search parameters, so C2 holds on any machine. Throughput and latency depend on the CPU and the SSD; we report ours under "Expected results" for reference, not as a claim. The paper used an Intel Core i9-14900K (24 cores), 64 GB DRAM and a 2 TB NVMe SSD.

The baselines in Table 3 (DiskANN, SPANN, Starling, MARGO, PipeANN) are third-party systems and are not part of this artifact. Their exact settings are in `workflows/PageANN_paper_params.md`.

## Requirements

- Linux (tested on Ubuntu 24.04), x86-64 CPU with AVX2 (check: `grep -c avx2 /proc/cpuinfo` prints a number above 0).
- An NVMe SSD. Results on SATA SSDs or network storage will differ substantially.
- Getting Started: about 3 GB of disk space.
- Detailed Instructions: 64 GB of DRAM for SIFT100M and SPACEV100M; 128 GB recommended for DEEP100M (the page-graph step loads the full 38 GB dataset and the graph into memory; with 64 GB, add swap). About 300 GB of free NVMe space for all three datasets (data and indexes).

## Getting Started (about 10 minutes)

**1. Install dependencies and build.**

```bash
sudo apt install make cmake g++ libaio-dev libgoogle-perftools-dev libboost-all-dev libmkl-full-dev python3
git clone https://github.com/Dingyi-Kang/PageANN.git
cd PageANN && git checkout pageann-fast27
mkdir build && cd build && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j && cd ..
```

**2. Download SIFT1M** into `sift1M/`:

```bash
cd sift1M
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_base.fvecs
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_query.fvecs
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_groundtruth.ivecs
cd ..
```

**3. Build and search a PageANN index** (from the repository root):

```bash
bash sift1M/build_pageann_sift1m.sh    # about 3 minutes
bash sift1M/search_pageann_sift1m.sh   # under 1 minute
```

**Expected result (C1):** the search prints one row per L value. At L = 40, Recall@10 is about 99.2% with about 22 mean I/Os; at L = 100, about 99.8% with about 49 mean I/Os. QPS and latency depend on your machine.

## Detailed Instructions

All steps use the scripts in `ae/`; nothing needs to be edited. Set one variable, a directory on your NVMe SSD with about 300 GB free, and run the scripts from the repository root. The build steps take hours, so we suggest running them inside `tmux` or with `nohup`.

```bash
export AE_DATA=/path/on/your/nvme/pageann_ae
```

### E0: Download the datasets (about 61 GB)

```bash
bash ae/download_datasets.sh            # all three, or name one: sift100m | spacev100m | deep100m
```

This downloads the exact base vectors, queries and ground truth used in the paper from [Hugging Face](https://huggingface.co/datasets/Dingy-Kang/PageANN-100M-datasets) and verifies their sha256 checksums. Download time depends on your connection.

### E1: Build the indexes

```bash
bash ae/build.sh sift100m
bash ae/build.sh spacev100m
bash ae/build.sh deep100m
```

Each run builds the Vamana graph, the page graph, the remapped ground truth and the navigation graph, with the paper's settings (table below). In the paper, index construction took 1.7 h (SIFT100M), 1.6 h (SPACEV100M) and 3.5 h (DEEP100M) on a 24-core machine; it is slower with fewer cores. The build memory budget is set automatically to 75% of your RAM (at most 48 GB); override it with `AE_BUILD_MEM_GB`.

### E2: Search and compare with Table 3

```bash
bash ae/search.sh sift100m
bash ae/search.sh spacev100m
bash ae/search.sh deep100m
```

Each run performs the paper's search sweep 5 times (about 20 minutes per dataset), averages the runs and prints the full sweep followed by a comparison with Table 3, for example (our SIFT100M re-run, one run):

```
Comparison with Table 3 at L=68
Metric         Measured    Table 3     Diff
Mean I/Os         55.10      54.20    +1.7%
Recall@10         89.22      89.56    -0.4%
QPS             3291.90    2799.84   +17.6%
Latency ms         4.84       5.68   -14.7%

C2 (mean I/Os within 5% of Table 3): PASS
```

Logs are kept in `$AE_DATA/<dataset>/results/`.

### Settings used by the scripts

| Setting | SIFT100M | SPACEV100M | DEEP100M |
|---|---|---|---|
| Data type / dimension | uint8 / 128 | int8 / 100 | float / 96 |
| Vamana `-R` / `-L` | 25 / 150 | 26 / 150 | 31 / 150 |
| `-B` (PQ chunks) | 2.2 (20) | 2.0 (18) | 5.9 (60) |
| Navigation graph | 1 sample per page, `-R 24` | same | same |
| Cached pages | 440,000 | 270,000 | 910,000 |
| Search | K 10, W 5, T 16, nav_L 10 | same | same |
| L compared with Table 3 | 68 | 50 | 38 |

### Expected results

Compare the row at the L given above with PageANN's row in Table 3. Mean I/Os are the claim (C2); throughput and latency are given for reference and depend on your hardware.

| Dataset | Throughput (QPS) | Latency (ms) | Mean I/Os | Recall@10 |
|---|---|---|---|---|
| SIFT100M | 2799.84 | 5.68 | 54.2 | 89.56% |
| SPACEV100M | 4129.38 | 3.86 | 35.9 | 90.21% |
| DEEP100M | 5326.06 | 2.99 | 30.10 | 90.18% |

Table 3 reports the L whose Recall@10 is closest to 0.9, averaged over 5 runs on the paper machine.

## Notes

- Build and search a PageANN index with the same version of this repository. See "Compatibility" in the README.
- `search_disk_index` reports PageANN's internal vector IDs. The build scripts remap the ground truth to these IDs automatically.
- The general-purpose scripts `scripts/build_pageann_index.sh` and `scripts/search_pageann_index.sh` remain available for other datasets.
- Further options are described in `workflows/PageANN_usage.md`. All paper settings, including the billion-scale datasets, are in `workflows/PageANN_paper_params.md`.
- Questions during the evaluation: please use HotCRP.
