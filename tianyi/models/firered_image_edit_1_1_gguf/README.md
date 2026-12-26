# vantagewithai FireRed-Image-Edit-1.1-GGUF

The scored weights use the **Q4_K_M** quantization. The TextEncodeQwenImageEditPlus node encodes the original instruction and source image. The graph uses an AuraFlow shift of 3, CFGNorm strength 1, 40 euler steps, the simple schedule, CFG 4 and CPU-seeded noise. The source is scaled to 1 megapixel using lanczos interpolation. [GGUF checkpoint](https://huggingface.co/vantagewithai/FireRed-Image-Edit-1.1-GGUF/tree/6882be7fafd594a3655d9fbcf5474ef141c34a86) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/firered_image_edit_1_1_gguf/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1_1_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model firered_image_edit_1_1_gguf
```

Run `M002141-edit-02` scored 50 edits on one A100. The ImgEdit Judge mean was **3.95/5 (0.790)**. The 15 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
