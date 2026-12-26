# OpenDalle on MetaX C500

OpenDalle is an SDXL model that generates images from text. The
[author's fast preset](https://huggingface.co/dataautogpt3/OpenDalle/blob/903212637ebf961e35f1bd85e7716d85e8212fa6/README.md#settings-for-opendalle-v10)
uses 35 DPM2 steps. As on A100, the runner uses FP16 weights, guidance 7.5
and 1024 × 1024 output with Karras sigmas disabled.

## Inference

Build the [shared C500 image](../README.md#setup)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads
the [checkpoint](https://huggingface.co/dataautogpt3/OpenDalle/tree/903212637ebf961e35f1bd85e7716d85e8212fa6)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/opendalle/run.sh \
  --prompt 'a red bicycle leaning against a brick wall' --seed 42 \
  --output /outputs/opendalle/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#opendalle-on-c500) uses the
first 100 prompts and CPU seeds 42–141. The A100 and C500 runs use the
same sampling settings.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model opendalle
```
