# SynthwavePunk v2 on MLU590

[SynthwavePunk v2](https://huggingface.co/ItsJayQz/SynthwavePunk-v2/tree/2dbc6632dd99973fc32799fbe8d0f9c58b6f8bda)
blends Synthwave and InkPunk in equal parts. Use `snthwve style` for the
synthwave palette or `nvinkpunk` for ink outlines.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root. The first run downloads the Diffusers
checkpoint from Hugging Face. The text encoder, UNet and VAE run in FP16.

```sh
bash tianyi/platforms/MLU_590/synthwave_punk_v2/run.sh \
  --prompt 'snthwve style, a tram crossing a bridge at dusk' \
  --seed 42 --output /outputs/tram.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model synthwave_punk_v2
```

The [A100 settings](../../../models/synthwave_punk_v2/config.json) use 50 PNDM
steps at 512 × 512 with guidance 7.5. [GenEval](../../../../evaluation/geneval/README.md)
uses the first 100 prompts unchanged, with CPU seeds 42–141.
