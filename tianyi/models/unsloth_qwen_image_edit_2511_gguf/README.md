# unsloth Qwen-Image-Edit-2511-GGUF

The scored weights use the **Q4_K_M** quantization. The TextEncodeQwenImageEditPlus node encodes the original instruction and source image. The graph uses an AuraFlow shift of 3, CFGNorm strength 1, 40 euler steps, the simple schedule, CFG 4 and CPU-seeded noise. The source is scaled to 1 megapixel using lanczos interpolation. [GGUF checkpoint](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/tree/0d33d9692b4b26212297240d87b0d4719aa4fd06) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/unsloth_qwen_image_edit_2511_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_qwen_image_edit_2511_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model unsloth_qwen_image_edit_2511_gguf
```

Run `M002129-edit-03` scored 50 edits on one A100. The ImgEdit Judge mean was **3.79/5 (0.758)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
