# DreamOmni2 7.6B GGUF

DreamOmni2 rewrites the edit instruction with the F16 GGUF vision-language model, then edits the image with the BF16 Kontext diffusion pipeline and the edit LoRA. The archived run used two A100s with 40 GB each, 30 denoising steps and guidance 3.5.

Example input · [input.png](input.png)

```bash
GPU_ID=0,1 bash tianyi/models/dreamomni2_gguf/run.sh --image /workspace/tianyi/models/dreamomni2_gguf/input.png \
    --prompt "Change the mug to light blue" --output /outputs/edited.png
GPU_ID=0,1 python3 -m evaluation.imgedit.evaluate --model dreamomni2_gguf
```

The 50-image ImgEdit run scored **0.68** (3.40/5). [Author code](https://github.com/dvlab-research/DreamOmni2/tree/b0b98e03bfc95c2bf0f27a5f9ca33d9b16a525b5) · [GGUF and edit LoRA](https://huggingface.co/rafacost/DreamOmni2-7.6B-GGUF/tree/4e2a53811edad29226f307572e2bcf0b497c1625) · [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33)
