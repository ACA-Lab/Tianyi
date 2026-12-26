# FLUX.2 Klein 9B virtual try-on

The virtual try-on LoRA takes three photographs in order, starting with the person, then the
target top and the target bottom. It runs at weight 1 on BF16 FLUX.2 Klein
Base 9B with sequential CPU offload. Inference keeps each reference at its
original size and generates at 768 × 1024 with 28 steps and guidance 2.5.

The launcher downloads the pinned base and adapter into the shared Hugging
Face cache. Accept the base model terms and authenticate before the first run.
[Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
· [Try-on adapter](https://huggingface.co/fal/flux-klein-9b-virtual-tryon-lora/tree/8b078b15c6d958ce48892b9ef31b66aa7587d792)

Example inputs · [mannequin.png](../../../models/klein_virtual_tryon/mannequin.png) · [shirt.png](../../../models/klein_virtual_tryon/shirt.png) · [jeans.png](../../../models/klein_virtual_tryon/jeans.png)

```sh
bash tianyi/platforms/MLU_590/klein_virtual_tryon/run.sh \
  --image /workspace/tianyi/models/klein_virtual_tryon/mannequin.png \
          /workspace/tianyi/models/klein_virtual_tryon/shirt.png \
          /workspace/tianyi/models/klein_virtual_tryon/jeans.png \
  --seed 42 \
  --prompt 'TRYON the top and pants in the second and third images on the person in the first image.' \
  --output /outputs/tryon.png
```

The evaluator downloads the same 50 unpaired outfits used on A100 and scores
each result with ImgEdit Judge. [Fashion-TB protocol](../../../../evaluation/fashion_tb/README.md)

```sh
python3 evaluation/fashion_tb/evaluate_MLU590.py --model klein_virtual_tryon
```
