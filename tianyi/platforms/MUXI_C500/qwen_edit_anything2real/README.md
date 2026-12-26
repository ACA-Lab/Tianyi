# Qwen Image Edit 2511 Anything2Real on MetaX C500

Anything2Real turns stylized images into photographic edits. The [A100 runner](../../../models/qwen_edit_anything2real/infer.py) resizes the RGB input to 512 × 512 and applies the final patched A adapter at weight 0.8. Generation uses BF16, 12 steps, true CFG 4 and sequential CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and [Anything2Real](https://huggingface.co/lrzjason/Anything2Real) from Hugging Face.

Example input · [avatar.png](../../../models/qwen_edit_anything2real/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_anything2real/run.sh \
  --image /workspace/tianyi/models/qwen_edit_anything2real/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/photo.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) generates 50 edits with CPU seeds 42–91 and scores each edit against the original image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_anything2real
```
