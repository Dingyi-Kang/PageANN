# PageANN Paper Experiment Parameters (FAST '27)

Parameters used for the PageANN results in the FAST '27 paper. Table 3 (100M-scale datasets, about 40% memory budget, Recall@10 = 0.9) is the main result reproduced by the artifact.

---

## Common Search Parameters

| Parameter | Flag | Value |
|---|---|---|
| Neighbors returned | `-K` | 10 |
| Beamwidth | `-W` | 5 |
| Query threads | `-T` | 16 (thread sweep: 1, 2, 4, 8, 16) |
| Nav graph search list | `--nav_L` | 10 |
| Distance | `--dist_fn` | `l2` |
| Repeats per configuration | | 5 |

## 100M-Scale Datasets (Table 3, about 40% memory budget)

### Build parameters

| Dataset | Type | Vamana `-R` | `-L` | PQ chunks | Vectors/page | Index prefix |
|---|---|---|---|---|---|---|
| SIFT100M | uint8 | 25 | 150 | 20 | 18 | `vamana_sift100M_R25_L150_PQ20_PGD447_PageANN` |
| SPACEV100M | int8 | 26 | 150 | 18 | 20 | `vamana_spacev100M_R26_L150_PQ18_PGD523_PageANN` |
| DEEP100M | float | 31 | 150 | 60 | 8 | `vamana_deep100M_R31_L150_PQ60_PGD255_PageANN` |

`PGD<N>` in the prefix is the maximum page-graph degree (neighbors per page), not the number of vectors per page.

Navigation graph: one sampled vector per page (`build_pageann_nav_graph --samples_per_page 1`, the default), max degree `-R 24`.

### Search parameters

| Dataset | `--num_pages_to_cache` | L sweep (`-L`) | L for the thread sweep |
|---|---|---|---|
| SIFT100M | 440000 | 28 33 38 43 48 53 58 63 68 73 78 83 88 93 98 103 108 113 118 123 | 73 |
| SPACEV100M | 270000 | 13 17 21 25 29 34 38 42 46 50 51 54 58 62 66 70 75 79 83 87 91 | 51 |
| DEEP100M | 910000 | 10 15 19 24 29 34 37 38 43 48 53 57 62 67 72 76 81 86 91 95 100 | not run |

Table 3 reports, for each dataset, the L whose Recall@10 is closest to 0.9, averaged over the 5 runs: L = 68 (SIFT100M), 50 (SPACEV100M), 38 (DEEP100M).

Memory used per dataset: all PQ codes, the navigation graph, and the cached pages.

### Example: SIFT100M

```bash
./build/apps/search_disk_index \
  --data_type uint8 --dist_fn l2 \
  --index_path_prefix <dir>/vamana_sift100M_R25_L150_PQ20_PGD447_PageANN \
  --query_file <dir>/query.public.10K.u8bin \
  --gt_file <dir>/vamana_sift100M_R25_L150_PQ20_PGD447_PageANN_gt \
  -K 10 -W 5 -T 16 --nav_L 10 \
  --num_pages_to_cache 440000 \
  -L 28 33 38 43 48 53 58 63 68 73 78 83 88 93 98 103 108 113 118 123
```

## Billion-Scale Datasets (about 20% memory budget)

| Dataset | Type | Vamana `-R` | `-L` | PQ chunks | Vectors/page |
|---|---|---|---|---|---|
| SIFT1B | uint8 | TODO | 150 | 21 | 18 |
| SPACEV1B | int8 | 25 | 150 | 21 | 20 |

## Notes

- All PageANN disk indexes were built with spare-space filling enabled (`--enable_spare_fill`, the default).
- The ground truth must be remapped to PageANN IDs (`<prefix>_gt`); see `workflows/PageANN_usage.md`.
- The page cache is chosen by profiling `<prefix>_sample_data.bin`, which `generate_page_graph` copies from the Vamana build.
- To cap memory: `sudo systemd-run --scope -p MemoryMax=<budget> ./build/apps/search_disk_index ...`
