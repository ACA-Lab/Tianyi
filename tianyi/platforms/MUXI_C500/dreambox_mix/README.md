# Dreambox Mix on MetaX C500

Dreambox Mix is a Stable Diffusion 1.5 model for illustrations. The
[O-fp16 checkpoint](https://huggingface.co/rim0/dreambox-mix/tree/078e5ce98f6267c895e37673d31579bec7721a8f)
includes the CLIP text encoder, UNet and VAE. All three run in FP16.

## Inference

[Set up the shared C500 image](../whitebox_cartoonizer/README.md).
The first run downloads the checkpoint and the
[SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).
The model generates a 512 × 512 image with 20 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/dreambox_mix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/dreambox_mix/bench.png
```

The default A100 launcher loads a separate CLIP model. For the same embedded
CLIP weights used in the A100 reference run, use this entry point on A100.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m tianyi.platforms.MUXI_C500.dreambox_mix.infer \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/dreambox_mix/bench-a100.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with device seeds 42 through 141. The CPU evaluator reports the mean of
single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreambox_mix
```
