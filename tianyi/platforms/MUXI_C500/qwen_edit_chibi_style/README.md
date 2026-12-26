# Qwen Edit 3D Chibi on MetaX C500

The [3D Chibi adapter](https://huggingface.co/rsshekhawat/Qwen-Edit-3DChibi-LoRA) turns a portrait into a stylized miniature with Qwen Image Edit 2509.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [portrait.jpg](../../../models/qwen_edit_chibi_style/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_chibi_style/run.sh \
  --image /workspace/tianyi/models/qwen_edit_chibi_style/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/result.png
```

The script adds the style prefix and center-crops the source to 512×512. The BF16 pipeline generates a 1024×1024 image with 25 steps, true CFG 5 and adapter weight 1.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 images and seeds as the A100 run. The judge sees the original instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_chibi_style
```
