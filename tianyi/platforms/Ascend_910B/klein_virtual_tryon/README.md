# FLUX.2 Klein 9B virtual try-on on Ascend 910B

Accept the [Klein Base 9B terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and sign in to Hugging Face. The [try-on LoRA](https://huggingface.co/fal/flux-klein-9b-virtual-tryon-lora) takes three photos in order — person, top and bottom.

```bash
bash tianyi/platforms/Ascend_910B/klein_virtual_tryon/run.sh \
  --image /outputs/person.jpg /outputs/top.jpg /outputs/bottom.jpg \
  --prompt 'TRYON the top and pants in the second and third photos on the person in the first photo.' \
  --output /outputs/outfit.png
```

Evaluate the 50 [Fashion-TB outfits](../../../../evaluation/fashion_tb/) at 768 × 1024.

```bash
python3 -m evaluation.fashion_tb.evaluate_ascend910b --model klein_virtual_tryon
```
