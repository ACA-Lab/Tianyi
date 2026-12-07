# Realistic Vision V4.0 noVAE on MetaX C500

Realistic Vision V4.0 is a Stable Diffusion model for photographic images. C500 and A100 use the same checkpoint and VAE in FP16. Both generate 512 × 512 images with 30 Euler Ancestral steps, guidance 5.0, and the same negative prompt. The C500 launcher enables the MACA compatibility setting for the seeded GPU generator used in acceptance.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/SG161222/Realistic_Vision_V4.0_noVAE/tree/1685907c0283c7278ba26c5fe561506f564b48d3)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v4_0_novae/run.sh \
  --prompt 'a photograph of ripe peaches on a kitchen table' --seed 42 --output /outputs/peaches.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.74375** on C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v4_0_novae
```
