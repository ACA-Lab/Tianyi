# Redshift Diffusion 768 on MetaX C500

Redshift Diffusion 768 generates images with a 3D-rendered look. C500 shares the A100 FP16 weights and DDIM settings. The C500 CLIP encoder duplicates single token batches to use its batch-two kernel and keeps the first result. The GenEval configuration uses 512 × 512 output, 50 steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/nitrosocke/redshift-diffusion-768/tree/30b5fd6173c924f9d63a205efd505843938d672d)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../README.md#setup)

```sh
bash tianyi/platforms/MUXI_C500/redshift_diffusion_768/run.sh \
  --prompt 'a redshift style render of a small robot' \
  --seed 42 --output /outputs/robot.png
```

In the UNet, C500 tiles both the attention output and the spatial output projections.

## Evaluation

Use the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) with the same CPU seeds as A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model redshift_diffusion_768
```
