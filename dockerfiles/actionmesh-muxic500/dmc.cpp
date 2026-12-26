#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Run DISO's forward kernels in cell-index order on the host.
#define __global__
#define __constant__
#define __device__
#define __host__
static thread_local int tid;
#include "forward.inc"

using namespace cudualmc;

static int offsets(int *counts, int size) {
    int total = 0;
    for (int i = 0; i < size; ++i) {
        int count = counts[i];
        counts[i] = total;
        total += count;
    }
    counts[size] = total;
    return total;
}

extern "C" void extract(float *grid, int x, int y, int z, float iso,
                        int *sizes, void **output) {
    CUDualMC<float, int> mesh;
    mesh.resize(x, y, z);
    std::vector<int> first(mesh.n_cells + 1);
    mesh.first_cell_used = first.data();
    for (tid = 0; tid < mesh.n_cells; ++tid)
        count_used_cells_kernel(mesh, grid, iso);

    int cells = offsets(first.data(), mesh.n_cells);
    mesh.n_used_cells = cells;
    std::vector<int> used(cells), edges(cells + 1), patches(cells + 1);
    std::vector<uint8_t> codes(cells);
    mesh.used_cell_index = used.data();
    mesh.used_cell_code = codes.data();
    mesh.used_to_first_mc_vert = edges.data();
    mesh.used_to_first_mc_patch = patches.data();
    for (tid = 0; tid < mesh.n_cells; ++tid)
        index_used_cells_kernel(mesh);
    for (tid = 0; tid < cells; ++tid) {
        count_cell_mc_verts_kernel(mesh, grid, iso);
        count_cell_patches_kernel(mesh, grid, iso);
    }

    mesh.n_quads = offsets(edges.data(), cells);
    mesh.n_verts = offsets(patches.data(), cells);
    std::vector<int> edge_cells(mesh.n_quads);
    std::vector<uint8_t> edge_types(mesh.n_quads);
    mesh.mc_vert_to_cell = edge_cells.data();
    mesh.mc_vert_type = edge_types.data();
    mesh.quads = new Quad<int>[mesh.n_quads];
    mesh.verts = new Vertex<float>[mesh.n_verts];
    for (tid = 0; tid < cells; ++tid) {
        index_cell_mc_verts_kernel(mesh, grid, iso);
        create_dmc_verts_kernel(mesh, grid, static_cast<Vertex<float> *>(nullptr), iso);
    }
    for (tid = 0; tid < mesh.n_quads; ++tid)
        create_quads_kernel(mesh);

    sizes[0] = mesh.n_verts;
    sizes[1] = mesh.n_quads;
    output[0] = mesh.verts;
    output[1] = mesh.quads;
}

extern "C" void release_mesh(void **output) {
    delete[] static_cast<Vertex<float> *>(output[0]);
    delete[] static_cast<Quad<int> *>(output[1]);
}
