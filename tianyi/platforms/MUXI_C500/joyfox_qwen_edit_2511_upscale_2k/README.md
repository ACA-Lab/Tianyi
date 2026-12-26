# Joyfox Upscale2K on MetaX C500

Joyfox Upscale2K is a LoRA for Qwen Image Edit 2511 that restores fine detail in photographs.
The pipeline takes an RGB image and an editing instruction. It chooses the output dimensions
from the source aspect ratio.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your card's render node.
The first run downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
and the [Joyfox adapter](https://huggingface.co/joyfox/Qwen-Image-Edit-2511-Upscale2K) from Hugging Face.

Example input · [bench-128.png](../../../models/joyfox_qwen_edit_2511_upscale_2k/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/joyfox_qwen_edit_2511_upscale_2k/run.sh \
  --image /workspace/tianyi/models/joyfox_qwen_edit_2511_upscale_2k/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/result.png
```

The BF16 pipeline uses sequential CPU offload. The [shared settings](../../../models/joyfox_qwen_edit_2511_upscale_2k/config.json)
specify 50 steps, true CFG 4 and a single space for the negative prompt.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and editing
instructions with CPU seeds 42–91. Prepare the inputs and generate the edits on
C500. Copy `outputs/joyfox_qwen_edit_2511_upscale_2k/imgedit50_muxic500`
to the same relative path on the A100 host before scoring.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_edit_2511_upscale_2k --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_edit_2511_upscale_2k --phase generate

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_edit_2511_upscale_2k --phase score
```

The A100 Judge scored the C500 edits **0.476** and the paired A100 edits **0.462**.
