# StudioGhibli.Redmond V2 on MetaX C500

[StudioGhibli.Redmond V2](https://huggingface.co/artificialguybr/StudioGhibli.Redmond-V2)
is a LoRA for animated illustrations. It runs on [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
in FP16 at scale 1.0. The runner adds the trigger words and uses a CPU
generator for 20 Euler steps at 512 × 512 with guidance 5.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository
root. The first run downloads the weights listed in [config.json](config.json).

```sh
bash tianyi/platforms/MUXI_C500/studio_ghibli_redmond_v2/run.sh \
  --prompt 'a small red train beside a lake' --seed 42 --output /outputs/train.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates and scores
one image for each of the first 100 prompts using seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model studio_ghibli_redmond_v2
```
