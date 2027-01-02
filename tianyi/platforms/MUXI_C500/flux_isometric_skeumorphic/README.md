# FLUX Isometric Skeumorphic 3D on MetaX C500

This LoRA guides FLUX.1-dev toward isometric 3D illustrations. Both platforms
use BF16 at 512 × 512, with 20 steps, guidance 3.5 and the same per-image seed.
The C500 runner computes the BF16 T5 embeddings and initial Philox noise on CPU.
[Adapter](https://huggingface.co/multimodalart/isometric-skeumorphic-3d-bnb/tree/cfd680f711c022aeaab22abd34fee5554e6976f5) ·
[Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

[Build the shared image and select a C500](../README.md#setup).
The runner downloads the public checkpoints on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_isometric_skeumorphic/run.sh \
  --prompt 'an isometric illustration of a greenhouse' --seed 42 --output /outputs/greenhouse.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_isometric_skeumorphic
```
