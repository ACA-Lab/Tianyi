# QuantStack Qwen-Image-Edit-GGUF

The scored weights use the **Q6_K** quantization. The TextEncodeQwenImageEdit node encodes the original instruction and source image. The graph uses an AuraFlow shift of 3.1, CFGNorm strength 1, 20 euler steps, the simple schedule, CFG 4 and CPU-seeded noise. [GGUF checkpoint](https://huggingface.co/QuantStack/Qwen-Image-Edit-GGUF/tree/acab6f9f09973bc8a128a1e04e809acb65784e1c) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/QuantStack/Qwen-Image-Edit-GGUF/tree/acab6f9f09973bc8a128a1e04e809acb65784e1c)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/quantstack_qwen_image_edit_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_qwen_image_edit_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model quantstack_qwen_image_edit_gguf
```

Run `M001639-edit-07` generated the 50 edits on one A100. Run `M001639-edit-08` evaluated those same images. The ImgEdit Judge mean was **3.82/5 (0.764)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
