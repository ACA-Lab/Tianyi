# Illustration Diffusion on MetaX C500

Illustration Diffusion is a Stable Diffusion 1.5 model for 2D illustrations.
Use `holliemengert artstyle` in a prompt to request the style described on the model card.

C500 uses the [A100 settings](../../../models/illustration_diffusion/config.json)
for FP16 inference at 512 × 512 with 20 PNDM steps and guidance 7.5.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node and run from the
repository root. The shared C500 image downloads the
[checkpoint](https://huggingface.co/ogkalu/Illustration-Diffusion/tree/d422f88702aafe2a62b3943aad1e094972c7a7fa),
[CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)
and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/v1-inference.yaml)
on first use.

```sh
bash tianyi/platforms/MUXI_C500/illustration_diffusion/run.sh \
  --prompt 'holliemengert artstyle, a red fox in a forest' --seed 42 \
  --output /outputs/illustration_diffusion/fox.png
```

## Evaluation

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with GPU seeds 42–141. The evaluation uses the prompts as written, without the style token.

C500 scored 0.66875 (79/80 single-object and 7/20 two-object prompts).
A100 scored 0.6625 (78/80 single-object and 7/20 two-object prompts).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustration_diffusion
```
