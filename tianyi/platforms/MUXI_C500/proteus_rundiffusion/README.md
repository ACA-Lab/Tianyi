# Proteus RunDiffusion on MetaX C500

Proteus RunDiffusion is an SDXL text-to-image checkpoint. C500 reuses the
A100 loader with the published FP16 components and Euler Ancestral sampler.
The [configuration](config.json) uses 768 × 768 output, 20 steps and guidance
8.5 for standard prompts. A CPU generator supplies the initial and ancestral
noise. The VAE decodes the image in FP32.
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

GenEval generates one image for each of the first 100 prompts with seeds
42–141 and averages the single-object and two-object accuracies.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_rundiffusion
```
