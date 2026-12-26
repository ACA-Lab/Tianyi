# Calcuis Qwen-Image-Edit GGUF

The ComfyUI workflow edits an image from a text instruction. It downloads the
[Q4_K_M diffusion model and Q4_0 text encoder](https://huggingface.co/calcuis/qwen-image-edit-gguf/tree/21e8c2eebaaa54fba9d017dfb295b3a545e8e01b)
and the [F16 PIG VAE](https://huggingface.co/calcuis/pig-vae/tree/7d210e17a1761e5b65b152812e260cec8df1b3ea).
The shared MLU590 image runs the archived BF16 workflow with 20 Euler steps,
the simple scheduler and CFG 2.5. Matrix and convolution TF32 are disabled.

Example input · [castle.jpg](../../../models/calcuis_qwen_image_edit_gguf/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/calcuis_qwen_image_edit_gguf/run.sh \
  --image /workspace/tianyi/models/calcuis_qwen_image_edit_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The evaluation uses the same 50 ImgEdit inputs and seeds as A100. After aligning
TF32 settings, the normalized Judge score was 0.778 on MLU590 and 0.762 on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model calcuis_qwen_image_edit_gguf
```
