"""Compile the CuMesh BVH host builder from its pinned CUDA source."""

import subprocess
import sys
from pathlib import Path


def main():
    source, build = map(Path, sys.argv[1:])
    build.mkdir(exist_ok=True)
    gpu_headers = build / "gpu"
    gpu_headers.mkdir(exist_ok=True)
    cuda_body = (source / "src/bvh.cu").read_text()
    common = (source / "include/gpu/common.h").read_text()
    node_header = (source / "include/gpu/bvh.cuh").read_text()
    body_start = cuda_body.index(
        "        m_nodes.clear();",
        cuda_body.index("void build(std::vector<Triangle>& triangles"),
    )
    body_stop = cuda_body.index(
        "        m_nodes_gpu.resize_and_copy_from_host(m_nodes);", body_start
    )
    body = cuda_body[body_start:body_stop]
    (build / "host_build_body.inc").write_text(body)

    helpers = common[
        common.index("inline __host__ __device__ float sign(") : common.index(
            "inline __host__ __device__ Eigen::Vector3f cylindrical_to_dir"
        )
    ]
    safe_divide = common[
        common.index("inline __host__ __device__ float safe_divide(") :
    ]
    (gpu_headers / "common.h").write_text(
        "#pragma once\n"
        "#include <Eigen/Dense>\n#include <iostream>\n#include <vector>\n#include <cmath>\n#include <cstdint>\n"
        "#define __host__\n#define __device__\n"
        "namespace cumesh::cubvh {\n"
        + helpers
        + safe_divide.split("return numerator / denominator;")[0]
        + "return numerator / denominator;\n}\n}\n"
    )

    node_start = node_header.index("struct TriangleBvhNode {")
    node_end = node_header.index("};", node_start) + 2
    node = node_header[node_start:node_end]
    bridge = """
#include <gpu/bounding_box.cuh>
#include <algorithm>
#include <array>
#include <functional>
#include <stack>
namespace cumesh::cubvh {
NODE_TYPE
using Eigen::Vector3f;

static void build_hierarchy(std::vector<TriangleBvhNode>& m_nodes, std::vector<Triangle>& triangles) {
    constexpr int BRANCHING_FACTOR = 4;
    constexpr uint32_t n_primitives_per_leaf = 8;
#include "host_build_body.inc"
}

extern "C" int cubvh_build_host(const float* vertices, int vertex_count,
                                 const int* indices, int face_count, int node_capacity,
                                 float* bounds, int* links, float* triangles, int64_t* ids) {
    if (face_count <= 8 || vertex_count < 1 || node_capacity < 1) return -1;
    std::vector<Triangle> order;
    order.reserve(face_count);
    for (int i = 0; i < face_count; ++i) {
        const int* f = indices + i * 3;
        for (int corner = 0; corner < 3; ++corner) {
            if (f[corner] < 0 || f[corner] >= vertex_count) return -2;
        }
        order.push_back({Eigen::Map<const Vector3f>(vertices + f[0] * 3),
                         Eigen::Map<const Vector3f>(vertices + f[1] * 3),
                         Eigen::Map<const Vector3f>(vertices + f[2] * 3), i});
    }
    std::vector<TriangleBvhNode> nodes;
    build_hierarchy(nodes, order);
    if (nodes.size() > static_cast<size_t>(node_capacity)) return -3;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        for (int axis = 0; axis < 3; ++axis) {
            bounds[6*i + axis] = node.bb.min[axis];
            bounds[6*i + 3 + axis] = node.bb.max[axis];
        }
        links[3*i] = node.left_idx;
        links[3*i + 1] = node.right_idx;
        links[3*i + 2] = node.escape_idx;
    }
    for (int i = 0; i < face_count; ++i) {
        const auto& t = order[i];
        ids[i] = t.id;
        for (int axis = 0; axis < 3; ++axis) {
            triangles[9*i + axis] = t.a[axis];
            triangles[9*i + 3 + axis] = t.b[axis];
            triangles[9*i + 6 + axis] = t.c[axis];
        }
    }
    return static_cast<int>(nodes.size());
}
}
"""
    path = build / "host_build.cpp"
    path.write_text(bridge.replace("NODE_TYPE", node))
    library = build / "cubvh_host_builder.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-I",
            str(build),
            "-I",
            str(source / "include"),
            "-I",
            str(source / "third_party/eigen"),
            str(path),
            "-o",
            str(library),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
