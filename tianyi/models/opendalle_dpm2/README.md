# OpenDalle on A100

[OpenDalle](https://huggingface.co/dataautogpt3/OpenDalle/tree/903212637ebf961e35f1bd85e7716d85e8212fa6) is an SDXL text-to-image model. This example uses the
author's 35-step DPM2 sampler with the normal noise schedule and guidance
7.5. The model generates a 1024 × 1024 image from the prompt alone.
For the original 512 × 512 Euler benchmark, see [OpenDalle](../opendalle/README.md).

## Inference

The first run downloads the checkpoint from Hugging Face. Both platforms
read the [same settings](config.json) and use OpenDalle's own VAE.

```sh
bash tianyi/models/opendalle_dpm2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) scores the first 100 prompts.
Both platforms draw the initial noise on CPU with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model opendalle_dpm2
```
