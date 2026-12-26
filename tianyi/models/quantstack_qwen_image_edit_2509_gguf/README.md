# QuantStack Qwen-Image-Edit-2509-GGUF

The scored weights use the **Q6_K** quantization. The TextEncodeQwenImageEditPlus node encodes the original instruction and source image. The graph uses an AuraFlow shift of 3.1, CFGNorm strength 1, 40 euler steps, the simple schedule, CFG 4 and CPU-seeded noise. [GGUF checkpoint](https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF/tree/84a3006979126011422eeeefe0c9485ddf431ef5) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/quantstack_qwen_image_edit_2509_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_qwen_image_edit_2509_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model quantstack_qwen_image_edit_2509_gguf
```

Run `M001638-edit-04` generated the 50 edits on one A100. Run `M001638-edit-05` evaluated those same images. The ImgEdit Judge mean was **3.84/5 (0.768)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
