# Poison on MetaX C500

Poison is a Stable Diffusion 1.5 text-to-image checkpoint. Both platforms use its embedded text encoder, UNet and VAE weights in FP16. They generate 512 × 512 images with 50 DDIM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator. On C500, the VAE decoder computes group normalization in FP32 and returns FP16 activations. [Published checkpoint](https://huggingface.co/Fansy/poison/tree/ed00a1a3300ecb30b15cea033f0268522ab19b51)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the checkpoint and pipeline configuration. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/poison/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval uses the same 100 prompts on both platforms. Mean category accuracy was **0.7250** on C500 and **0.7375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model poison
```
