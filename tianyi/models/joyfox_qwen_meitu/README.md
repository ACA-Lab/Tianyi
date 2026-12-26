# joyfox Qwen-Image-Edit-MeiTu

The FP8 MeiTu UNet uses the four-step BF16 Lightning V1.0 adapter at strength 1. Its native LayerStyle node letterboxes the original image with Lanczos interpolation, resizing the longer side to 1152 pixels and rounding dimensions up to a multiple of 16. The latent takes that per-image size. The sampler uses four Euler steps, the simple scheduler, CFG 1 and AuraFlow shift 3.1. [Geometry node](https://github.com/chflame163/ComfyUI_LayerStyle/blob/c0fb64d0ebcb81c6c445a8af79ecee24bc3845b0/py/image_scale_by_aspect_ratio_v2.py) [Model](https://huggingface.co/joyfox/Qwen-Image-Edit-MeiTu/tree/511dbfc6e1f1a9cab8fbb46c710b9d493bd7036c) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/joyfox_qwen_meitu/run.sh \
  --image /workspace/tianyi/models/joyfox_qwen_meitu/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model joyfox_qwen_meitu
```

Run `M000970-edit-02` scored 50 edits on one A100. The ImgEdit Judge mean was **3.91/5 (0.782)**. The 14 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
