# ChenkinNoob XL v0.5 on MetaX C500

[ChenkinNoob XL v0.5](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.5)
is an SDXL checkpoint for text-to-image generation. The shared C500 image
fetches the checkpoint and SDXL configuration from Hugging Face.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated card's render node and run from
the repository root.

```sh
bash tianyi/platforms/MUXI_C500/chenkinnoob_xl_v0_5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [A100 benchmark configuration](../../../models/chenkinnoob_xl_v0_5/config.json)
uses FP16, 1024 × 1024 pixels, 28 Euler steps and guidance 5.5. The model
card recommends Euler ancestral for general use.

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100
prompts with seeds 42–141. The CPU evaluator averages single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chenkinnoob_xl_v0_5
```
