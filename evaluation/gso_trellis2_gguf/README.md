# TRELLIS.2 GGUF Q4 on GSO

This evaluation uses the first registered Google Scanned Objects (2022) fixture from the [Hunyuan3D-1 GSO protocol](../gso_hunyuan3d_1/). It downloads the frozen RGB rendering and reference OBJ, generates one mesh at seed 42, and samples 20,000 points per mesh using trimesh. The scorer applies bounding-box normalization, the frozen reference transform and up to 20 rigid ICP iterations. Symmetric surface Chamfer-L1 measures residual geometric distance. This single-object diagnostic has unknown training overlap. [Dataset](https://arxiv.org/abs/2204.11918)

```sh
bash scripts/run_a100.sh a100-cu124-trellis-cpp \
  python -m evaluation.gso_trellis2_gguf.evaluate
```

## MetaX C500

Use the [shared C500 image](../../tianyi/platforms/MUXI_C500/trellis2_gguf_q4/)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The evaluator
downloads the same tableware rendering and scan, reconstructs the mesh
and writes `metrics.json` under `outputs/trellis2_gguf_q4/gso1/`.

```sh
python3 -m evaluation.gso_trellis2_gguf.evaluate_MUXIC500
```
