# LAANN

An I/O-aware disk-based approximate nearest neighbor search system that co-optimizes CPU computation and I/O access for high-throughput vector search on SSDs.

## About

LAANN extends [PageANN](https://github.com/Dingyi-Kang/PageANN) with three complementary techniques that make graph search explicitly I/O-aware:

- **Look-ahead search**: Adapts the search strategy across query phases — prioritizing in-memory neighbors in the approach phase to reduce wasted I/Os, and maximizing I/O parallelism in the convergence phase to minimize tail latency.
- **Priority I/O–CPU pipeline**: Fills CPU idle time during I/O waits with deferred work ordered by relevance to the next I/O decision, supported by a customized candidate pool with an overflow area.
- **Lightweight in-memory graph index**: A Vamana graph over page centroids, searched using compressed vectors, that seeds the disk graph candidate pool with high-quality candidates before the first I/O is issued.

### Key Differences from Prior Disk-Based ANNS Systems

| Property | DiskANN | Starling / MARGO | PipeANN | PageANN | **LAANN** |
|---|---|---|---|---|---|
| Page-aligned disk graph | | | | ✓ | ✓ |
| Cached graph nodes support | ✓ | ✓ | | ✓ | ✓ |
| Phase-aware search strategy | | | ✓ | | ✓ |
| Relevance-ordered CPU pipeline | | | | | ✓ |
| In-memory graph (full-precision dist.) | | ✓ | ✓ | ✓ | |
| Lightweight in-memory graph (approx. dist.) | | | | | ✓ |

### Performance

At Recall@10 = 0.9 on 100M-scale datasets (memory budget = 0.5× dataset size, T=16 threads):

| Dataset | vs. PageANN (QPS) | vs. DiskANN (QPS) | I/O reduction vs. PageANN |
|---|---|---|---|
| SIFT100M | 1.41× | 3.47× | 37% fewer |
| SPACEV100M | 2.12× | 4.66× | 58% fewer |
| DEEP100M | 1.96× | 3.36× | 58% fewer |

On billion-scale datasets the advantage widens further due to longer search paths and higher I/O contention.

## Quick Demo: SIFT1M

Try LAANN on the SIFT1M benchmark (1M × 128-dim float vectors) to see the performance improvement firsthand.

**Download the dataset** (see [sift1M/README.md](sift1M/README.md)):
```bash
cd sift1M
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_base.fvecs
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_query.fvecs
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_groundtruth.ivecs
```

**Build the index** — data conversion, Vamana graph, LAANN page graph, nav graph, and page reordering in one script:
```bash
bash sift1M/build_laann_sift1m.sh
```

**Search** — sweeps multiple L values to produce a recall–latency curve:
```bash
bash sift1M/search_laann_sift1m.sh
```

See **[sift1M/build_laann_sift1m.sh](sift1M/build_laann_sift1m.sh)** and **[sift1M/search_laann_sift1m.sh](sift1M/search_laann_sift1m.sh)** for full parameter details.

## Credits

LAANN is built on top of [PageANN](https://github.com/Dingyi-Kang/PageANN), which in turn builds on Microsoft Research's DiskANN:
- PageANN repository: https://github.com/Dingyi-Kang/PageANN
- DiskANN repository: https://github.com/microsoft/DiskANN
- Original DiskANN paper: Subramanya et al., "DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node", NeurIPS 2019

**Original DiskANN**: Copyright (c) Microsoft Corporation  
**PageANN / LAANN modifications**: Copyright (c) 2025 Dingyi Kang

## Authors

**Dingyi Kang** — University of Texas at Dallas  
**Juncheng Yang** — Harvard University  
**Bingzhe Li** — University of Texas at Dallas

Email: dingyikangosu@gmail.com

## License

MIT License — see [LICENSE](LICENSE) file for details.

This project contains:
- DiskANN components: Copyright (c) Microsoft Corporation
- PageANN / LAANN modifications: Copyright (c) 2025 Dingyi Kang

## Building LAANN

### Prerequisites

**Linux (Ubuntu 20.04+)**:
```bash
sudo apt install make cmake g++ libaio-dev libgoogle-perftools-dev clang-format libboost-all-dev
sudo apt install libmkl-full-dev
```

**Earlier Ubuntu versions**: Install Intel MKL manually from the [oneAPI MKL installer](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html).

### Build Instructions

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j
```

## Usage

For detailed workflow and command-line instructions, see:
- **[LAANN Usage Guide](workflows/LAANN_usage.md)**: Complete workflow for building and searching LAANN indexes
- **[Paper Experiment Parameters](workflows/Paper%20experiments%20parameters.md)**: Exact parameters to reproduce results from the paper

## Key Tools

### Main Applications

- `build_vamana_disk_index`: Build Vamana vector-level disk index (first step)
- `generate_laann_graph`: Convert Vamana index to LAANN page-graph format with nav-graph construction
- `generate_page_graph`: Convert Vamana index to PageANN page-graph format (baseline)
- `recommend_vamana_graph_degree`: Recommend optimal graph degree parameters for a given memory budget
- `search_disk_index`: Search the LAANN or PageANN index

### Utility Tools

- `build_laann_nav_graph`: Build the lightweight in-memory navigation graph for LAANN
- `compute_groundtruth`: Compute ground truth nearest neighbors for recall evaluation
- `generate_reorder_pq`: Regenerate PQ codes with different compression levels
- `reorder_pages_by_frequency`: Reorder disk pages by access frequency for faster cache warm-up

## Contributing

Contributions are welcome. Please feel free to submit issues or pull requests.

## Acknowledgments

Special thanks to Microsoft Research for open-sourcing DiskANN, and to the PageANN authors, which form the foundation of this work.
