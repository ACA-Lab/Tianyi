# Klein Base 4B Spritesheet LoRA on MLU590

The adapter turns a reference image into a 2 × 2 sprite sheet. The runner prefixes the prompt with `2x2 sprite sheet` and samples a 512 × 512 image with BF16 weights, 8 steps, guidance 4 and a CPU seed. [Adapter](https://huggingface.co/fal/flux-2-klein-4b-spritesheet-lora/tree/6d3128f9223f585251ad3a02dd0d8082c9b5ca3f) · [Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d)

Example input · [avatar.png](../../../models/klein_spritesheet_lora/avatar.png)

```sh
bash tianyi/platforms/MLU_590/klein_spritesheet_lora/run.sh \
  --image /workspace/tianyi/models/klein_spritesheet_lora/avatar.png \
  --prompt 'A sprite sheet of this character walking.' \
  --seed 42 --output /outputs/sprites.png
```

ImgEdit evaluates 50 source images and passes their original instructions to the Judge.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_spritesheet_lora
```
