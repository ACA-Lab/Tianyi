# FLUX.2 dev NF4 on MLU590

This checkpoint supplies the FLUX.2 dev transformer and text encoder in NF4. The MLU590 adapter keeps the packed weights and uses BF16 for their computation. The launcher retrieves the pinned Hugging Face checkpoint and uses model CPU offload. The FLUX.2 rotary tables retain the original FP64 computation on CPU. [Checkpoint](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit/tree/c30ad107542e63f222f864a8de510204394fb18a)

Example input · [castle.jpg](../../../models/flux2_dev_bnb_4bit_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux2_dev_bnb_4bit_edit/run.sh \
  --image /workspace/tianyi/models/flux2_dev_bnb_4bit_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_dev_bnb_4bit_edit
```

The 50-image ImgEdit run retains each original RGB reference and generates a 1024 × 1024 image with 50 steps, guidance 4, and CPU-seeded noise.
