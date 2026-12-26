# calcuis Qwen-Image-Edit GGUF on MetaX C500

This quantized Qwen-Image-Edit model applies text instructions to an input image. C500 uses the A100 ComfyUI workflow with the author's GGUF loaders, BF16 sampling and Lanczos resizing to one megapixel. It uses 20 Euler steps, the simple schedule and CFG 2.5. The first run downloads the pinned [Q4_K_M model and Q4_0 encoder](https://huggingface.co/calcuis/qwen-image-edit-gguf/tree/21e8c2eebaaa54fba9d017dfb295b3a545e8e01b) and [PIG VAE](https://huggingface.co/calcuis/pig-vae/tree/7d210e17a1761e5b65b152812e260cec8df1b3ea).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE`.

Example input · [castle.jpg](../../../models/calcuis_qwen_image_edit_gguf/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/calcuis_qwen_image_edit_gguf/run.sh \
  --image /workspace/tianyi/models/calcuis_qwen_image_edit_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model calcuis_qwen_image_edit_gguf
```

[ImgEdit50](../../../../evaluation/imgedit/README.md) uses the same images, instructions, seeds and Judge settings as A100. Both accepted runs scored **0.762**.
