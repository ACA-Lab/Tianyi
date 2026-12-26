# Qwen-Image-Edit-Pruning on MetaX C500

[Qwen-Image-Edit-Pruning](https://huggingface.co/OPPOer/Qwen-Image-Edit-Pruning/tree/76126935bcf30bb1a31217e186aac6caa3482a0b)
edits one RGB image from a text instruction in four denoising steps.
The C500 runner keeps the BF16 weights in host memory before enabling
sequential CPU offload. It uses the [A100 sampling settings](../../../models/qwen_image_edit_pruning/config.json)
with true CFG 1 and lets the pipeline choose the output resolution.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the model from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_image_edit_pruning/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/qwen_image_edit_pruning/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_pruning/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) generates 50 edits with CPU
seeds 42–91. The normalized score was 0.714 on C500 and 0.710 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_pruning
```
