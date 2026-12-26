# Qwen Edit 2511 Extract Outfit on MetaX C500

The [Extract Outfit LoRA](https://huggingface.co/prithivMLmods/QIE-2511-Extract-Outfit)
uses [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
to lay out clothing from a photograph as a flat mockup. The model takes
the full RGB image and prepends the extraction instruction to the prompt.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the base weights and adapter.

Example input · [mannequin.png](../../../models/qwen_edit_extract_outfit/mannequin.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_extract_outfit/run.sh \
  --image /workspace/tianyi/models/qwen_edit_extract_outfit/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/result.png
```

The [A100 configuration](../../../models/qwen_edit_extract_outfit/config.json)
uses BF16, sequential CPU offload and an adapter weight of 1. Sampling takes
40 steps with true CFG 4, guidance 1 and a single space as the negative prompt.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 single-turn edits
with CPU seeds 42–91. The Judge receives the original instruction,
source image and generated result. C500 scored 2.15/5 and A100 scored 2.20/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_extract_outfit
```
