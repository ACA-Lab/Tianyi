# Qwen Image Edit 2509 InScene on MetaX C500

[FlyMyAI InScene](https://huggingface.co/flymy-ai/qwen-image-edit-2509-inscene-lora)
changes the camera angle or action in an existing scene. The LoRA runs at
weight 1 on [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads both checkpoints from Hugging Face.

Example input · [mug.png](../../../models/qwen_edit_inscene_2509/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_inscene_2509/run.sh \
  --image /workspace/tianyi/models/qwen_edit_inscene_2509/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

The [A100 pipeline](../../../models/qwen_edit_inscene_2509/infer.py) scales
the image to fit within 768 × 768 while preserving its aspect ratio.
Sampling uses BF16, 50 steps, true CFG 4 and a CPU generator.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds
42–91. The judge scores each result against the original image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_inscene_2509
```
