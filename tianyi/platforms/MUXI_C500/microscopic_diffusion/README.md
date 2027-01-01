# Microscopic Diffusion on MetaX C500

[Microscopic Diffusion](https://huggingface.co/Fictiverse/Stable_Diffusion_Microscopic_model)
generates microscopy-style images from text prompts.

## Inference

[Build the shared image and select a C500](../README.md#setup). The runner
uses the [A100 settings](../../../models/microscopic_diffusion/config.json)
for 512 × 512 images, FP16 weights, 50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/microscopic_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates images for the
first 100 prompts with CPU seeds 42–141. The CPU detector scores the objects
in the original prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model microscopic_diffusion
```
