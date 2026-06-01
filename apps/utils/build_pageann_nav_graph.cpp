// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.
//
// PageANN: Navigation Graph Construction
// Samples vectors inline from the PageANN disk index — no separate
// generate_sample_for_nav_graph step or intermediate metadata files needed.
// Copyright (c) 2025 Dingyi Kang <dingyikangosu@gmail.com>. All rights reserved.
// Licensed under the MIT license.

#include <omp.h>
#include <boost/program_options.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>

#include "defaults.h"
#include "index.h"
#include "index_factory.h"
#include "parameters.h"
#include "utils.h"

namespace po = boost::program_options;

// Generate K evenly distributed page IDs from N total pages.
// Formula: selected_page[i] = i * (N-1) / (K-1)   (integer division)
// Example: K=4, N=10 → [0, 3, 6, 9]
// Matches the same formula used in build_laann_nav_graph.cpp and pq_flash_index.cpp.
std::vector<uint32_t> generate_sampled_page_ids(uint32_t num_total_pages, uint32_t num_sampled_pages) {
    std::vector<uint32_t> selected;
    if (num_total_pages == 0 || num_sampled_pages == 0) return selected;
    num_sampled_pages = std::min(num_sampled_pages, num_total_pages);
    selected.reserve(num_sampled_pages);
    if (num_sampled_pages == 1) { selected.push_back(0); return selected; }
    for (uint32_t i = 0; i < num_sampled_pages; ++i)
        selected.push_back((uint64_t)i * (num_total_pages - 1) / (num_sampled_pages - 1));
    return selected;
}

template<typename T>
int build_nav_graph(const std::string& index_file,
                    const std::string& output_prefix,
                    const std::string& dist_fn,
                    const std::string& data_type,
                    float               sample_percentage,
                    uint32_t R, uint32_t L,
                    float alpha, uint32_t num_threads,
                    uint32_t num_sampled_pages = 0)
{
    std::cout << "========================================" << std::endl;
    std::cout << "Building PageANN Navigation Graph" << std::endl;
    std::cout << "========================================" << std::endl;

    // ── 1. Read PageANN index metadata ───────────────────────────────────────
    std::ifstream idx(index_file, std::ios::binary);
    if (!idx.is_open()) {
        std::cerr << "Error: Cannot open index file: " << index_file << std::endl;
        return -1;
    }

    uint32_t nr, nc;
    idx.read((char*)&nr, sizeof(uint32_t));
    idx.read((char*)&nc, sizeof(uint32_t));

    uint64_t disk_nnodes, disk_ndims, page_size_meta;
    uint64_t medoid_meta, max_node_len_meta, nnodes_per_sector_meta, pq_ndims_meta, max_degree_meta;
    idx.read((char*)&disk_nnodes,            sizeof(uint64_t));
    idx.read((char*)&disk_ndims,             sizeof(uint64_t));
    idx.read((char*)&page_size_meta,         sizeof(uint64_t));
    idx.read((char*)&medoid_meta,            sizeof(uint64_t));
    idx.read((char*)&max_node_len_meta,      sizeof(uint64_t));
    idx.read((char*)&nnodes_per_sector_meta, sizeof(uint64_t));
    idx.read((char*)&pq_ndims_meta,          sizeof(uint64_t));
    idx.read((char*)&max_degree_meta,        sizeof(uint64_t));

    const size_t   points_num      = static_cast<size_t>(disk_nnodes);
    const size_t   dim             = static_cast<size_t>(disk_ndims);
    const uint32_t nnodes_per_page = static_cast<uint32_t>(nnodes_per_sector_meta);

    std::cout << "Index: " << index_file << std::endl;
    std::cout << "  Points: " << points_num << ", Dim: " << dim
              << ", Nodes/page: " << nnodes_per_page << std::endl;

    // ── 2. Determine sampling mode and compute selected pages ────────────────
    const uint32_t num_total_pages = static_cast<uint32_t>((points_num + nnodes_per_page - 1) / nnodes_per_page);
    bool page_subsampling = (num_sampled_pages > 0 && num_sampled_pages < num_total_pages);

    uint32_t sampling_interval;  // used only in normal mode; stored in header for search
    uint32_t num_samples;
    std::vector<uint32_t> selected_pages;

    if (page_subsampling) {
        // Page subsampling: evenly distribute num_sampled_pages across all pages.
        // selected_page[i] = i * (N-1) / (K-1), always including both endpoints.
        selected_pages = generate_sampled_page_ids(num_total_pages, num_sampled_pages);
        num_samples = static_cast<uint32_t>(selected_pages.size());
        sampling_interval = 0;  // not used in this mode; stored as sentinel in header
        std::cout << "  Page subsampling: " << num_samples << " pages out of " << num_total_pages
                  << " (every ~" << num_total_pages / num_samples << " pages)" << std::endl;
        std::cout << "  First few selected pages: ";
        for (size_t i = 0; i < std::min((size_t)8, selected_pages.size()); ++i)
            std::cout << selected_pages[i] << " ";
        if (selected_pages.size() > 8) std::cout << "...";
        std::cout << std::endl;
    } else {
        // Normal mode: fixed interval derived from sample_percentage.
        if (sample_percentage <= 0) sample_percentage = 0.05f;
        sampling_interval = static_cast<uint32_t>(
            std::max(std::round((1.0f / sample_percentage) / nnodes_per_page), 1.0f) * nnodes_per_page);
        num_samples = static_cast<uint32_t>((points_num + sampling_interval - 1) / sampling_interval);
        std::cout << "  Sampling: " << (1.0f / sampling_interval * 100.0f) << "%"
                  << " (interval=" << sampling_interval << ", samples=" << num_samples << ")" << std::endl;
    }

    // ── 3. Extract sampled vectors from disk index ────────────────────────
    T* sampled_data = new T[(size_t)num_samples * dim]();
    const uint32_t report_interval = std::max(1000U, num_samples / 100);

    std::cout << "Extracting sampled vectors..." << std::endl;
    for (uint32_t i = 0; i < num_samples; ++i) {
        // Page 0 is metadata; data pages start at page 1.
        // Always take the top vector (offset 0) from the selected page.
        uint64_t page_id = page_subsampling
            ? selected_pages[i]
            : (uint64_t)i * (sampling_interval / nnodes_per_page);
        const uint64_t file_offset = (page_id + 1) * diskann::defaults::SECTOR_LEN;

        idx.seekg(file_offset, std::ios::beg);
        idx.read((char*)(sampled_data + (size_t)i * dim), dim * sizeof(T));

        if (!idx.good()) {
            std::cerr << "\nError reading sample " << i << std::endl;
            delete[] sampled_data;
            return -1;
        }
        if ((i + 1) % report_interval == 0 || i == num_samples - 1)
            std::cout << "\r  " << (i + 1) << "/" << num_samples << std::flush;
    }
    std::cout << std::endl;
    idx.close();

    // ── 4. Write temp sampled data file (required by DiskANN index.build) ──
    // dim-stride buffer → save_bin writes correctly (no padding interleaving).
    const std::string temp_data_file = output_prefix + "_nav_temp_sampled.bin";
    diskann::save_bin<T>(temp_data_file, sampled_data, num_samples, dim);
    delete[] sampled_data;

    // ── 5. Determine metric ───────────────────────────────────────────────
    diskann::Metric metric;
    if      (dist_fn == "l2")     metric = diskann::Metric::L2;
    else if (dist_fn == "mips")   metric = diskann::Metric::INNER_PRODUCT;
    else if (dist_fn == "cosine") metric = diskann::Metric::COSINE;
    else {
        std::cerr << "Error: Unsupported dist_fn. Use l2/mips/cosine" << std::endl;
        std::remove(temp_data_file.c_str());
        return -1;
    }

    // ── 6. Build Vamana graph on sampled data ─────────────────────────────
    diskann::cout << "Building Vamana graph: R=" << R << " L=" << L
                  << " alpha=" << alpha
                  << " threads=" << (num_threads == 0 ? omp_get_num_procs() : (int)num_threads)
                  << std::endl;

    auto index_build_params = diskann::IndexWriteParametersBuilder(L, R)
                                  .with_alpha(alpha)
                                  .with_saturate_graph(false)
                                  .with_num_threads(num_threads)
                                  .build();
    auto filter_params = diskann::IndexFilterParamsBuilder().build();
    auto config = diskann::IndexConfigBuilder()
                      .with_metric(metric)
                      .with_dimension(dim)
                      .with_max_points(num_samples)
                      .with_data_load_store_strategy(diskann::DataStoreStrategy::MEMORY)
                      .with_graph_load_store_strategy(diskann::GraphStoreStrategy::MEMORY)
                      .with_data_type(data_type)
                      .is_dynamic_index(false)
                      .with_index_write_params(index_build_params)
                      .is_enable_tags(false)
                      .is_pq_dist_build(false)
                      .build();

    auto index_factory = diskann::IndexFactory(config);
    auto index = index_factory.create_instance();

    auto build_start = std::chrono::high_resolution_clock::now();
    index->build(temp_data_file, num_samples, filter_params);
    double build_secs = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - build_start).count();
    diskann::cout << "Vamana build time: " << build_secs << "s" << std::endl;

    // ── 7. Save nav graph with embedded sampling metadata ─────────────────
    const std::string temp_vamana_prefix = output_prefix + "_nav_temp";
    const std::string final_graph_file   = output_prefix + "_nav_graph.index";
    const std::string final_data_file    = output_prefix + "_nav_data.bin";

    index->save(temp_vamana_prefix.c_str());  // → temp_prefix (graph) + temp_prefix.data

    // Read Vamana graph
    std::ifstream temp_in(temp_vamana_prefix, std::ios::binary);
    if (!temp_in.is_open()) {
        std::cerr << "Error: Cannot open temp Vamana graph: " << temp_vamana_prefix << std::endl;
        return -1;
    }
    uint64_t file_size_orig;
    uint32_t max_degree_orig, entry_point_orig;
    uint64_t num_frozen_pts;
    temp_in.read((char*)&file_size_orig,   sizeof(uint64_t));
    temp_in.read((char*)&max_degree_orig,  sizeof(uint32_t));
    temp_in.read((char*)&entry_point_orig, sizeof(uint32_t));
    temp_in.read((char*)&num_frozen_pts,   sizeof(uint64_t));

    std::vector<std::vector<uint32_t>> adjacency_lists;
    size_t bytes_read = sizeof(uint64_t) + 2 * sizeof(uint32_t) + sizeof(uint64_t);
    while (bytes_read < file_size_orig) {
        uint32_t num_neighbors;
        temp_in.read((char*)&num_neighbors, sizeof(uint32_t));
        std::vector<uint32_t> neighbors(num_neighbors);
        temp_in.read((char*)neighbors.data(), num_neighbors * sizeof(uint32_t));
        adjacency_lists.push_back(std::move(neighbors));
        bytes_read += sizeof(uint32_t) + num_neighbors * sizeof(uint32_t);
    }
    temp_in.close();

    const uint32_t num_nodes = static_cast<uint32_t>(adjacency_lists.size());

    uint64_t final_file_size = sizeof(uint64_t) + 5 * sizeof(uint32_t);
    for (const auto& nbrs : adjacency_lists)
        final_file_size += sizeof(uint32_t) + nbrs.size() * sizeof(uint32_t);

    // Header: [file_size][num_nodes][max_degree][entry_point][sampling_interval][nnodes_per_page][num_total_pages]
    // num_total_pages (7th field): 0 = normal fixed-interval mode;
    //   >0 = page subsampling mode — search uses generate_sampled_page_ids(num_total_pages, num_nodes)
    //   to reconstruct which pages were selected (same formula as build).
    const uint32_t header_total_pages = page_subsampling ? num_total_pages : 0;
    std::ofstream graph_out(final_graph_file, std::ios::binary);
    graph_out.write((char*)&final_file_size,    sizeof(uint64_t));
    graph_out.write((char*)&num_nodes,          sizeof(uint32_t));
    graph_out.write((char*)&max_degree_orig,    sizeof(uint32_t));
    graph_out.write((char*)&entry_point_orig,   sizeof(uint32_t));
    graph_out.write((char*)&sampling_interval,  sizeof(uint32_t));
    graph_out.write((char*)&nnodes_per_page,    sizeof(uint32_t));
    graph_out.write((char*)&header_total_pages, sizeof(uint32_t));
    for (const auto& nbrs : adjacency_lists) {
        uint32_t n = static_cast<uint32_t>(nbrs.size());
        if (n > 255) {
            std::cerr << "Warning: node has " << n << " neighbors, clamping to 255" << std::endl;
            n = 255;
        }
        graph_out.write((char*)&n, sizeof(uint32_t));
        graph_out.write((char*)nbrs.data(), n * sizeof(uint32_t));
    }
    graph_out.close();

    // Move nav data, remove temp files
    std::rename((temp_vamana_prefix + ".data").c_str(), final_data_file.c_str());
    std::remove(temp_vamana_prefix.c_str());
    std::remove(temp_data_file.c_str());

    std::cout << "========================================" << std::endl;
    std::cout << "Navigation Graph Built Successfully!" << std::endl;
    std::cout << "  Graph      : " << final_graph_file << std::endl;
    std::cout << "  Data       : " << final_data_file << std::endl;
    std::cout << "  Entry point: " << entry_point_orig << std::endl;
    std::cout << "  Max degree : " << max_degree_orig << std::endl;
    std::cout << "  Samples    : " << num_samples
              << " (interval=" << sampling_interval << ")" << std::endl;
    std::cout << "  Build time : " << build_secs << "s" << std::endl;
    std::cout << "========================================" << std::endl;

    index.reset();
    return 0;
}

int main(int argc, char** argv)
{
    std::string data_type, dist_fn, index_file, output_prefix;
    uint32_t R, L, num_threads, num_sampled_pages;
    float alpha, sample_percentage;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type",
                           po::value<std::string>(&data_type)->required(),
                           "data type <int8/uint8/float>");
        desc.add_options()("dist_fn",
                           po::value<std::string>(&dist_fn)->required(),
                           "distance function <l2/mips/cosine>");
        desc.add_options()("index_file",
                           po::value<std::string>(&index_file)->required(),
                           "PageANN disk index file (.index)");
        desc.add_options()("output_prefix",
                           po::value<std::string>(&output_prefix)->required(),
                           "output prefix for nav graph files");
        desc.add_options()("sample_percentage",
                           po::value<float>(&sample_percentage)->default_value(0.05f),
                           "fraction of vectors to sample (e.g. 0.05 for 5%). Ignored when --num_sampled_pages is set.");
        desc.add_options()("num_sampled_pages",
                           po::value<uint32_t>(&num_sampled_pages)->default_value(0),
                           "Sample exactly this many pages using evenly distributed selection: "
                           "selected_page[i] = i*(N-1)/(K-1). Takes top vector of each selected page. "
                           "0 = disabled (use --sample_percentage instead).");
        desc.add_options()("max_degree,R",
                           po::value<uint32_t>(&R)->default_value(64),
                           "max graph degree");
        desc.add_options()("Lbuild,L",
                           po::value<uint32_t>(&L)->default_value(100),
                           "build complexity");
        desc.add_options()("alpha",
                           po::value<float>(&alpha)->default_value(1.2f),
                           "alpha for graph density");
        desc.add_options()("num_threads,T",
                           po::value<uint32_t>(&num_threads)->default_value(0),
                           "threads (0 = all available)");

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) { std::cout << desc; return 0; }
        po::notify(vm);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return -1;
    }

    try {
        if      (data_type == "float")  return build_nav_graph<float>  (index_file, output_prefix, dist_fn, data_type, sample_percentage, R, L, alpha, num_threads, num_sampled_pages);
        else if (data_type == "int8")   return build_nav_graph<int8_t> (index_file, output_prefix, dist_fn, data_type, sample_percentage, R, L, alpha, num_threads, num_sampled_pages);
        else if (data_type == "uint8")  return build_nav_graph<uint8_t>(index_file, output_prefix, dist_fn, data_type, sample_percentage, R, L, alpha, num_threads, num_sampled_pages);
        else {
            std::cerr << "Error: Unsupported data type. Use int8/uint8/float" << std::endl;
            return -1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
}
