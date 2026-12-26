# IrisMix v2 on MetaX C500

[IrisMix v2](https://huggingface.co/natsusakiyomi/IrisMix) is a Stable
Diffusion checkpoint for anime illustrations. The pipeline uses 40 DPM++
SDE Karras steps at 512 × 512 with guidance 9.5. It enlarges the latents
by 2.5× and refines them at strength 0.6 for a 1280 × 1280 image.
The initial and Brownian noise generators both run on CPU.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository
root. The first run downloads the weights listed in [config.json](config.json).

```sh
bash tianyi/platforms/MUXI_C500/iris_mix_v2/run.sh \
  --prompt 'a small red train beside a lake' --seed 42 --output /outputs/train.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates and scores
one image for each of the first 100 prompts using seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model iris_mix_v2
```
