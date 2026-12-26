# CharHelper on MetaX C500

[CharHelper V2](https://huggingface.co/ManglerFTW/CharHelper/tree/35574ea3389f983e6b6acb664171b70f389b065b)
is a Stable Diffusion 2.1 model for character design and digital portraits.
The runner downloads the [Diffusers conversion](https://huggingface.co/ManglerFTW/CharHelper/discussions/1)
from Hugging Face and uses the model's native 768 × 768 resolution.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference),
set `MUXI_RENDER_DEVICE` to the assigned render node and run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/charhelper/run.sh \
  --prompt 'charhelper, a portrait of a forest ranger, digital painting' \
  --seed 42 --output /outputs/charhelper/ranger.png
```

The pipeline uses FP16, 50 PNDM steps, guidance 7.5 and an empty negative
prompt. On C500, the CLIP text encoder uses causal attention to keep each
token from attending to later tokens.

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model charhelper
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unchanged prompts
and CPU seeds 42–141. The detector runs on CPU. The [archived A100 configuration](../../../models/charhelper/config.json)
defaults to 512 × 512. For the comparison, both platforms use 768 × 768,
within the [author's recommended range for V2](https://huggingface.co/ManglerFTW/CharHelper/blob/35574ea3389f983e6b6acb664171b70f389b065b/README.md#L257).
