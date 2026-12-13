use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=src/mlu_backend/shim.cc");
    println!("cargo:rerun-if-changed=src/mlu_backend/shim.h");
    println!("cargo:rerun-if-env-changed=CANDLE_TORCH_ROOT");
    println!("cargo:rerun-if-env-changed=CANDLE_NEUWARE_ROOT");

    if env::var_os("CARGO_FEATURE_MLU").is_none() {
        return;
    }

    let torch_root = PathBuf::from(
        env::var("CANDLE_TORCH_ROOT").unwrap_or_else(|_| {
            "/torch/venv3/pytorch/lib/python3.12/site-packages".to_string()
        }),
    );
    let neuware_root = PathBuf::from(
        env::var("CANDLE_NEUWARE_ROOT").unwrap_or_else(|_| "/usr/local/neuware".to_string()),
    );

    cc::Build::new()
        .cpp(true)
        .file("src/mlu_backend/shim.cc")
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-fPIC")
        .flag_if_supported("-D_GLIBCXX_USE_CXX11_ABI=1")
        .include("src")
        .include(torch_root.join("torch/include"))
        .include(torch_root.join("torch/include/torch/csrc/api/include"))
        .include(torch_root.join("torch_mlu/csrc/include"))
        .include(torch_root.join("torch_mlu/csrc/include/api/include"))
        .include(neuware_root.join("include"))
        .compile("candle_mlu_shim");

    let torch_lib = torch_root.join("torch/lib");
    let mlu_lib = torch_root.join("torch_mlu/csrc/lib");
    let ops_lib = torch_root.join("torch_mlu_ops/lib");
    let neuware_lib = neuware_root.join("lib64");
    for dir in [&torch_lib, &mlu_lib, &ops_lib, &neuware_lib] {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    for lib in [
        "torch_mlu_ops",
        "torch_mlu",
        "torch",
        "torch_cpu",
        "c10",
        "cnrt",
        "cnnl",
        "stdc++",
    ] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
