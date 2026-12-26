# Unsloth Qwen-Image-Edit-2509 GGUF on MetaX C500

The [Q4_K_M checkpoint](https://huggingface.co/unsloth/Qwen-Image-Edit-2509-GGUF/tree/48752c5393a687d8db127a0a31367c54b8104296) edits one image from a text instruction.
The workflow scales the image to one megapixel with Lanczos and uses the
[Qwen Image VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) and [scaled FP8 Qwen 2.5 VL encoder](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your assigned render node. The first run downloads all three files from Hugging Face.

Example input · [castle.jpg](../../../models/unsloth_qwen_image_edit_2509_gguf/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/unsloth_qwen_image_edit_2509_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_qwen_image_edit_2509_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The BF16 sampler uses 40 Euler steps, the simple schedule, CFG 4 and CPU noise.
The workflow sets AuraFlow shift to 3 and CFGNorm strength to 1.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.762** on C500 and **0.780** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_qwen_image_edit_2509_gguf
```
