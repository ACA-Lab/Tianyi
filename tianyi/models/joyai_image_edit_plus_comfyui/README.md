# jdopensource JoyAI-Image-Edit-Plus-ComfyUI

```sh
python3 evaluation/imgedit/evaluate.py --model joyai_image_edit_plus_comfyui
```

The author’s single-reference workflow loads the BF16 JoyAI Plus UNet, its Qwen3-VL-8B encoder and Wan 2.1 VAE. Positive and negative conditioning both receive the original image, with an empty negative instruction. The graph samples a 1024 × 1024 latent with 30 Euler steps, the normal scheduler, CFG 4, and pre-CFG normalization at strength 1. [Model](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Plus-ComfyUI/tree/d99f015974e9e5c720288e0c3c48343e71ebc036) · [Text encoder](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Plus-ComfyUI/tree/d99f015974e9e5c720288e0c3c48343e71ebc036) · [VAE](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Plus-ComfyUI/tree/d99f015974e9e5c720288e0c3c48343e71ebc036)

Run `M000940-edit-03` scored 50 edits with two A100s visible to ComfyUI. The ImgEdit Judge mean was **3.67/5 (0.734)**. The 14 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
