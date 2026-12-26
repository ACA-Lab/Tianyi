# unsloth Qwen-Image-Edit-2509-GGUF

The scored weights use the **Q4_K_M** quantization. The TextEncodeQwenImageEditPlus node encodes the original instruction and source image. The graph uses an AuraFlow shift of 3, CFGNorm strength 1, 40 euler steps, the simple schedule, CFG 4 and CPU-seeded noise. The source is scaled to 1 megapixel using lanczos interpolation. [GGUF checkpoint](https://huggingface.co/unsloth/Qwen-Image-Edit-2509-GGUF/tree/48752c5393a687d8db127a0a31367c54b8104296) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/unsloth_qwen_image_edit_2509_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_qwen_image_edit_2509_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model unsloth_qwen_image_edit_2509_gguf
```

Run `M002128-edit-02` scored 50 edits on one A100. The ImgEdit Judge mean was **3.90/5 (0.780)**. The 14 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
