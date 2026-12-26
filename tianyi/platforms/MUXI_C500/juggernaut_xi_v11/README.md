# Juggernaut XI v11 on MetaX C500

Juggernaut XI v11 is an SDXL checkpoint for photorealistic image generation.
The [A100 pipeline](../../../models/juggernaut_xi_v11/) loads the FP16 components
and uses the model's Euler scheduler. For GenEval, it generates one 512 × 512
image per prompt with 50 steps, guidance 7.5, an empty negative prompt and
a seeded CPU generator. The VAE decodes in FP32.

## Inference

Use the shared [C500 image](../../../../dockerfiles/README.md) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads
the [published components](https://huggingface.co/RunDiffusion/Juggernaut-XI-v11/tree/f836518c7a75f47a9e26bc661ff9509ef2ceb7c0)
on first use.

```sh
bash tianyi/platforms/MUXI_C500/juggernaut_xi_v11/run.sh \
  --prompt 'a photograph of a cobblestone street after rain' \
  --seed 42 --output /outputs/street.png
```

## Evaluation

[GenEval100](../../../../evaluation/geneval/README.md) uses seeds 42–141 for
the first 100 prompts. Both platforms scored **0.85** with 80/80
single-object and 14/20 two-object prompts correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xi_v11
```
