# FLUX.2 Klein 9B virtual try-on on MetaX C500

The [fal try-on LoRA](https://huggingface.co/fal/flux-klein-9b-virtual-tryon-lora/tree/8b078b15c6d958ce48892b9ef31b66aa7587d792)
dresses a person using separate photos of a top and a bottom. The
[FLUX.2 Klein base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
pipeline runs in BF16 with sequential CPU offload and LoRA scale 1.0.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the allocated render node and export an `HF_TOKEN`
with access to the base model.

Example inputs · [mannequin.png](../../../models/klein_virtual_tryon/mannequin.png) · [shirt.png](../../../models/klein_virtual_tryon/shirt.png) · [jeans.png](../../../models/klein_virtual_tryon/jeans.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_virtual_tryon/run.sh \
  --image /workspace/tianyi/models/klein_virtual_tryon/mannequin.png \
          /workspace/tianyi/models/klein_virtual_tryon/shirt.png \
          /workspace/tianyi/models/klein_virtual_tryon/jeans.png \
  --prompt 'TRYON the top and pants in the second and third images on the person in the first image.' \
  --seed 42 --output /outputs/outfit.png
```

The pipeline generates a 768 × 1024 image in 28 steps with guidance 2.5.

## Evaluation

[Fashion-TB](../../../../evaluation/fashion_tb/README.md) uses 50 unpaired
outfits and seeds 42–91. The normalized mean was **0.646** on C500 and
**0.674** on A100.

```sh
python3 -m evaluation.fashion_tb.evaluate_MUXIC500 --model klein_virtual_tryon
```
