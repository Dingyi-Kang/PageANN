# Artifact Evaluation: PageANN (FAST '27)

This guide is for the FAST '27 artifact evaluation of **"PageANN: Scalable I/O-Efficient Disk-Based Approximate Nearest Neighbor Search with Page-Aligned Graph"**. It reproduces PageANN's results in Table 3 of the paper: throughput, latency and mean I/Os at Recall@10 = 0.9 on three 100M-scale datasets with a memory budget of about 40% of the dataset size.

**Availability:** the artifact is the tag `pageann-fast27` of https://github.com/Dingyi-Kang/PageANN, archived on Zenodo: [doi:10.5281/zenodo.25219687](https://doi.org/10.5281/zenodo.25219687).

## Claims

| # | Claim | How to check |
|---|---|---|
| C1 | PageANN builds and searches correctly; Recall@10 is above 99% on SIFT1M. | Getting Started (about 10 minutes) |
| C2 | On SIFT100M, SPACEV100M and DEEP100M, PageANN's mean I/Os per query match Table 3 within about 5%, at a similar Recall@10. | Detailed Instructions, E1 |
| C3 | PageANN's throughput (QPS) and latency are in the range reported in Table 3. | Detailed Instructions, E1 |

Mean I/Os depend only on the index and the search parameters, so C2 holds on any machine. Throughput and latency (C3) depend on the CPU and the SSD, so they can differ from the paper. The paper used an Intel Core i9-14900K (24 cores), 64 GB DRAM and a 2 TB NVMe SSD.

The baselines in Table 3 (DiskANN, SPANN, Starling, MARGO, PipeANN) are third-party systems and are not part of this artifact. Their exact settings are in `workflows/PageANN_paper_params.md`.

## Requirements

- Linux (tested on Ubuntu 24.04), x86-64 CPU with AVX2 (check: `grep -c avx2 /proc/cpuinfo` prints a number above 0).
- An NVMe SSD. Results on SATA SSDs or network storage will differ substantially.
- Getting Started: about 3 GB of disk space.
- Detailed Instructions: 64 GB of DRAM for index construction, and about 70 GB (SIFT100M, SPACEV100M) to 150 GB (DEEP100M) of SSD space per dataset.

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

**Expected result:** the search prints one row per L value. Recall@10 is about 99.2% at L = 40 and 99.8% at L = 100.

## Detailed Instructions

### E0: Download the 100M datasets

Use [big-ann-benchmarks](https://github.com/harsha-simhadri/big-ann-benchmarks):

```bash
python create_dataset.py --dataset bigann-100M     # SIFT100M
python create_dataset.py --dataset msspacev-100M   # SPACEV100M
python create_dataset.py --dataset deep-100M       # DEEP100M
```

Each command downloads the first 10^8 base vectors, the query set and the 100M ground truth, already in the binary format PageANN uses.

### E1: Build and search each dataset

For each dataset, edit the CONFIGURE section of `scripts/build_pageann_index.sh` with the values below and run it. Set `BASE_DATA`, `QUERY` and `ORIG_GT` to the downloaded files. Then edit and run `scripts/search_pageann_index.sh`, with `INDEX_PREFIX` set to the PageANN prefix printed by the build and `GT_FILE` set to `<INDEX_PREFIX>_gt.bin` (the remapped ground truth written by the build).

| Setting | SIFT100M | SPACEV100M | DEEP100M |
|---|---|---|---|
| `DATA_TYPE` / `DIM` | `uint8` / 128 | `int8` / 100 | `float` / 96 |
| `N_POINTS` | 100000000 | 100000000 | 100000000 |
| `VAMANA_R` | 25 | 26 | 31 |
| `VAMANA_L` | 150 | 150 | 150 |
| `VAMANA_B` (gives PQ chunks) | 2.2 (20) | 2.0 (18) | 5.9 (60) |
| `VAMANA_M` | below your DRAM, e.g. 48 on a 64 GB machine | same | same |
| `NAV_R` / `NAV_SAMPLES_PER_PAGE` | 24 / 1 | 24 / 1 | 24 / 1 |
| `CACHE_RATIO` (pages cached) | 0.0792 (440,000) | 0.054 (270,000) | 0.0728 (910,000) |
| `NAV_L` / `W` / `T` / `K` | 10 / 5 / 16 / 10 | 10 / 5 / 16 / 10 | 10 / 5 / 16 / 10 |
| `L_VALUES` | `28 33 38 43 48 53 58 63 68 73 78 83 88 93 98 103 108 113 118 123` | `13 17 21 25 29 34 38 42 46 50 51 54 58 62 66 70 75 79 83 87 91` | `10 15 19 24 29 34 37 38 43 48 53 57 62 67 72 76 81 86 91 95 100` |
| L to compare with Table 3 | 68 | 50 | 38 |

In the paper, index construction took 1.7 h (SIFT100M), 1.6 h (SPACEV100M) and 3.5 h (DEEP100M) on a 24-core machine; it is slower with fewer cores. One search sweep takes about 4 minutes; the 5 repeats for all three datasets take about 1 hour. In total, E1 takes about 8 hours plus download time.

### Expected results

Compare the row at the L given above with PageANN's row in Table 3:

| Dataset | Throughput (QPS) | Latency (ms) | Mean I/Os |
|---|---|---|---|
| SIFT100M | 2799.84 | 5.68 | 54.2 |
| SPACEV100M | 4129.38 | 3.86 | 35.9 |
| DEEP100M | 5326.06 | 2.99 | 30.10 |

Table 3 reports the L whose Recall@10 is closest to 0.9, averaged over 5 runs. In our own re-run of SIFT100M on a different machine (Intel Core i9-13900, KIOXIA NVMe SSD), L = 68 gave 55.1 mean I/Os, Recall@10 = 89.2% and 3,292 QPS.

## Notes

- Build and search a PageANN index with the same version of this repository. See "Compatibility" in the README.
- `search_disk_index` reports PageANN's internal vector IDs. The build scripts remap the ground truth to these IDs automatically.
- Further options are described in `workflows/PageANN_usage.md`. All paper settings, including the billion-scale datasets, are in `workflows/PageANN_paper_params.md`.
- Questions during the evaluation: please use HotCRP.
