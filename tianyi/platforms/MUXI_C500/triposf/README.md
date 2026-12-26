# TripoSF on MetaX C500

TripoSF's VAE reconstructs a mesh from its surface geometry. The launcher uses
the author's 256-to-1024 VAE checkpoint and FP16 inference. Sparse convolutions
accumulate in FP32 on both platforms.
[Checkpoint](https://huggingface.co/VAST-AI/TripoSF/tree/b2b9757572417d34767d88b36a81c43153f0b818/vae)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
TIANYI_ASSET_DIR=/path/to/meshes bash tianyi/platforms/MUXI_C500/triposf/run.sh \
  --mesh /assets/input.obj --output /outputs/reconstructed.obj --seed 42
```

The evaluation reconstructs five Dora Level 1 meshes and reports mean
symmetric Chamfer-L1 in normalized coordinates.
[Evaluation](../../../../evaluation/dora_triposf/README.md)

```sh
python3 -m evaluation.dora_triposf.evaluate_MUXIC500 --model triposf
```
