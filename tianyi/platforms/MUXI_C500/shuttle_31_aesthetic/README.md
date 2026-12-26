# Shuttle 3.1 Aesthetic on MetaX C500

[Shuttle 3.1 Aesthetic](https://huggingface.co/shuttleai/shuttle-3.1-aesthetic/tree/6e1883042a221853a4b8a89cd6b563bcfe784741)
generates 1024 × 1024 images from text with a BF16 FLUX pipeline.
The C500 runner uses model CPU offload and the [A100 sampling settings](../../../models/shuttle_31_aesthetic/config.json)
of 4 steps, guidance 3.5 and a 256-token T5 limit.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card. The runner downloads the checkpoint
from Hugging Face on first use.

```sh
tianyi/platforms/MUXI_C500/shuttle_31_aesthetic/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each
of the first 100 prompts using CPU seeds 42–141. C500 scored 0.78125 and A100 scored 0.7875. The detector disagreed on one image.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_31_aesthetic
```
