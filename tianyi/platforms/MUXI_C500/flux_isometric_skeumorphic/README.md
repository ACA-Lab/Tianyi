# FLUX Isometric Skeumorphic 3D on MetaX C500

This LoRA guides FLUX.1-dev toward isometric 3D illustrations. Both platforms
use BF16 at 512 × 512, with 20 steps, guidance 3.5 and the same per-image seed.
The C500 runner reconstructs the initial CUDA Philox draw on the host.
[Adapter](https://huggingface.co/multimodalart/isometric-skeumorphic-3d-bnb/tree/cfd680f711c022aeaab22abd34fee5554e6976f5) ·
[Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.
The runner downloads the public checkpoints on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_isometric_skeumorphic/run.sh \
  --prompt 'an isometric illustration of a greenhouse' --seed 42 --output /outputs/greenhouse.png
```

The 100-prompt GenEval run scored **0.89375** on C500 and **0.91875** on A100.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_isometric_skeumorphic
```
