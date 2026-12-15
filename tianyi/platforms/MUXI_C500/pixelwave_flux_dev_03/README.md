# PixelWave FLUX.1-dev 03 on MetaX C500

[PixelWave FLUX.1-dev 03](https://huggingface.co/mikeyandfriends/PixelWave_FLUX.1-dev_03/tree/0da454d0c56e707e0b30b0581f1ff8596afef08c)
generates 1024 × 1024 images from text with a BF16 FLUX pipeline.
The C500 runner uses model CPU offload and the [A100 sampling settings](../../../models/pixelwave_flux_dev_03/config.json)
of 30 steps, guidance 3.5 and a 512-token T5 limit.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card. The runner downloads the checkpoint
from Hugging Face on first use.

```sh
tianyi/platforms/MUXI_C500/pixelwave_flux_dev_03/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each
of the first 100 prompts using CPU seeds 42–141. Both platforms scored 0.91875 and agreed on all 100 images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelwave_flux_dev_03
```
