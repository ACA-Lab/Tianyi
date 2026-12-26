# vantagewithai Qwen-Image-Edit-2511-GGUF

The scored weights use the **Q4_K_M** quantization. The TextEncodeQwenImageEditPlus node encodes the original instruction and source image. The graph uses an AuraFlow shift of 3, CFGNorm strength 1, 40 euler steps, the simple schedule, CFG 4 and CPU-seeded noise. The source is scaled to 1 megapixel using lanczos interpolation. [GGUF checkpoint](https://huggingface.co/vantagewithai/Qwen-Image-Edit-2511-GGUF/tree/e46674c6c19a2de7a7f7e0a42227c5bb70f114cd) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/vantage_qwen_image_edit_2511_gguf/run.sh \
  --image /workspace/tianyi/models/vantage_qwen_image_edit_2511_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model vantage_qwen_image_edit_2511_gguf
```

Run `M002150-edit-02` generated the 50 edits on one A100. Run `M002150-edit-03` evaluated those same images. The ImgEdit Judge mean was **3.81/5 (0.762)**. The 17 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
