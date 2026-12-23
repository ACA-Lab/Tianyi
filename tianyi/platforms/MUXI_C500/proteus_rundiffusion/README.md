# Proteus RunDiffusion on MetaX C500

Proteus RunDiffusion is an SDXL text-to-image checkpoint. C500 reuses the
A100 loader with the published FP16 components and Euler Ancestral sampler.
Both platforms use 768 × 768 output, 20 steps and guidance 7.0. They decode
the final latents with the full VAE in FP32.
[Published checkpoint](https://huggingface.co/dataautogpt3/Proteus-RunDiffusion/tree/d65461fa756243981751c2cc895889af911bb045)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/proteus_rundiffusion/run.sh \
  --prompt 'a watercolor painting of a quiet mountain lake' --seed 42 \
  --output /outputs/proteus_rundiffusion/lake.png
```

## Evaluation

On the first 100 GenEval prompts with seeds 42–141, C500 scored **0.66875**
and A100 scored **0.69375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_rundiffusion
```
