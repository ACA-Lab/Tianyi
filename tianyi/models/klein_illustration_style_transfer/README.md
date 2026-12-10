# FLUX.2 Klein Illustration Style Transfer

Transfer the illustration style of a reference image to a content image on one A100. Inference uses the BF16 Klein 4B checkpoint, the `cifk4002` LoRA, 16 steps and guidance 4.0. The content aspect ratio determines the output dimensions, with the long side set to 768 and dimensions rounded to multiples of 64. [Base checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) · [Adapter](https://huggingface.co/nappa114514/Flux_Klein_illustration_style_transfer/tree/bbc56a6dcaf298ff316263939aad5b60d44a2ae3)

Example inputs · [castle.jpg](castle.jpg) · [flux-clay.jpg](flux-clay.jpg)

```bash
bash scripts/run_a100.sh a100-cu124-klein-style-transfer python -m tianyi.models.klein_illustration_style_transfer.infer \
    --image /workspace/tianyi/models/klein_illustration_style_transfer/castle.jpg /workspace/tianyi/models/klein_illustration_style_transfer/flux-clay.jpg \
    --prompt 'Transfer the style of image2 to image1.' --seed 42 --output /outputs/stylized.png
```

[OmniConsistency evaluation](../../../evaluation/omni_consistency/README.md)
