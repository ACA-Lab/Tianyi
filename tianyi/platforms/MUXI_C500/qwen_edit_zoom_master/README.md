# Qwen Edit 2511 Zoom Master on MetaX C500

Zoom Master reframes an image around a region highlighted in red.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
and the [adapter](https://huggingface.co/prithivMLmods/QIE-2511-Zoom-Master) from Hugging Face.

Example input · [marked-sign.png](../../../models/qwen_edit_zoom_master/marked-sign.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_zoom_master/run.sh \
  --image /workspace/tianyi/models/qwen_edit_zoom_master/marked-sign.png \
  --prompt 'Show a close-up of the sign.' \
  --seed 42 --output /outputs/result.png
```

Mark the region of interest in red. The pipeline resizes the marked image to 512×512 and adds the zoom instruction.
The [shared configuration](../../../models/qwen_edit_zoom_master/config.json) uses 16 steps,
true CFG 4 and adapter weight 1. The BF16 pipeline produces a 512×512 image
with sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates the 50 fixed edits with CPU seeds 42 through 91.
The judge compares each result with the source image and editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_zoom_master
```
