# Qwen Light Restoration V2 on MetaX C500

[Light Restoration V2](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Light_restoration/tree/ec37e0648c491f533456f801ac9aac936af3c3aa) removes harsh shadows and uneven lighting.
It uses [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)
with a LoRA scale of 1. The pipeline uses BF16 and sequential CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the weights from Hugging Face.

Example input · [portrait.jpg](../../../models/qwen_edit_light_restoration/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_light_restoration/run.sh \
  --image /workspace/tianyi/models/qwen_edit_light_restoration/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/edit.png
```

The runner fits the input within 512 × 512 using Lanczos resampling
and preserves the aspect ratio. It increases contrast by a factor of 1.8 before editing.
Sampling uses 20 steps, true CFG 4 and CPU-generated noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.680** on C500 and **0.682** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_light_restoration
```
