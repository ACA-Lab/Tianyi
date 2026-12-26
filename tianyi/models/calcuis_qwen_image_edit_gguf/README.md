# calcuis qwen-image-edit-gguf

The launcher uses the recorded BF16 UNet setting. The author’s nodes load the Q4_K_M diffusion weights, the merged Q4_0 vision-language encoder (author option 3) and the F16 PIG VAE. A Lanczos interpolation scales the original image to one megapixel. The graph uses 20 Euler steps with the simple scheduler, CFG 2.5, AuraFlow shift 3 and CPU-seeded noise. [PIG nodes](https://github.com/calcuis/gguf/tree/cb433968a4d42c59fc344d659ad94200b6c16689) [Model](https://huggingface.co/calcuis/qwen-image-edit-gguf/tree/21e8c2eebaaa54fba9d017dfb295b3a545e8e01b) · [Text encoder](https://huggingface.co/calcuis/qwen-image-edit-gguf/tree/21e8c2eebaaa54fba9d017dfb295b3a545e8e01b) · [VAE](https://huggingface.co/calcuis/pig-vae/tree/7d210e17a1761e5b65b152812e260cec8df1b3ea)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/calcuis_qwen_image_edit_gguf/run.sh \
  --image /workspace/tianyi/models/calcuis_qwen_image_edit_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model calcuis_qwen_image_edit_gguf
```

Run `M000324-edit-20` generated the 50 edits on one A100. Run `M000324-edit-21` evaluated those same images. The ImgEdit Judge mean was **3.81/5 (0.762)**. The 15 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
