# Shakker AWPortrait-FL on MetaX C500

[AWPortrait-FL](https://huggingface.co/Shakker-Labs/AWPortrait-FL) is a
FLUX.1-dev fine-tune for portrait and fashion photography. This example uses
the full BF16 checkpoint at 768 × 1024 with 24 steps and guidance 3.5.

## Generate a portrait

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shakker_awportrait_fl/run.sh \
  --prompt 'A studio portrait of a tailor in a navy jacket, soft side lighting' \
  --seed 42 --output /outputs/shakker_awportrait_fl/portrait.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42 through 141. The C500 generates one image per prompt and the
CPU scores the images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_fl
```

The [paired A100 command](../../../../evaluation/geneval/MUXI_C500.md#matching-c500-sampling-on-a100)
uses the same BF16 checkpoint, resolution and step count.
