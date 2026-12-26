# Qwen Edit 2511 Unblur Upscale on MetaX C500

Unblur Upscale restores detail in low-resolution images.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
and the [adapter](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Unblur-Upscale) from Hugging Face.

Example input · [bench-blurred.png](../../../models/qwen_edit_2511_unblur_upscale/bench-blurred.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_unblur_upscale/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_unblur_upscale/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/result.png
```

To reproduce the benchmark, the script resizes the photo to 512×512, downsamples to 256×256, applies a Gaussian blur with radius 2.5 and returns to 512×512 before inference.
The [shared configuration](../../../models/qwen_edit_2511_unblur_upscale/config.json) uses 16 steps,
true CFG 4 and adapter weight 1. The BF16 pipeline produces a 768×768 image
with sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates the 50 fixed edits with CPU seeds 42 through 91.
The judge compares each result with the source image and editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_unblur_upscale
```
