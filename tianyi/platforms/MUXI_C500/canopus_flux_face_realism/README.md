# Canopus FLUX FaceRealism on MetaX C500

Canopus FaceRealism is a LoRA that gives FLUX.1-dev a photorealistic style. The inference entry adds the adapter's `Realism, ` activation phrase to each prompt. Both platforms use BF16 with model CPU offload, 1024 × 1024 images, 50 Flow Match Euler steps, guidance 3.5, a 512-token limit, and a seeded GPU generator. The C500 launcher enables MetaX's A100-compatible random number mode.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and LoRA on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Canopus adapter](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-FaceRealism/tree/4eda8ba56ceaac22dee09ceb07aa5cb224d0f379)

```sh
bash tianyi/platforms/MUXI_C500/canopus_flux_face_realism/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.9125** on both platforms. GenEval scores images against the original prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model canopus_flux_face_realism
```
