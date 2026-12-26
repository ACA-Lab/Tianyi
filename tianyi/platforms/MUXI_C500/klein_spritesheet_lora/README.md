# FLUX.2 Klein Spritesheet LoRA on MetaX C500

Spritesheet LoRA turns a reference image into a 2 × 2 sprite sheet. Both platforms generate at 512 × 512 with eight denoising steps, guidance 4 and a CPU seed. C500 encodes the reference with the original BF16 VAE weights on CPU, then sends the packed reference latents and image IDs to the accelerator. The first run downloads the pinned [Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d) and [Spritesheet LoRA](https://huggingface.co/fal/flux-2-klein-4b-spritesheet-lora/tree/6d3128f9223f585251ad3a02dd0d8082c9b5ca3f).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [avatar.png](../../../models/klein_spritesheet_lora/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_spritesheet_lora/run.sh \
  --image /workspace/tianyi/models/klein_spritesheet_lora/avatar.png \
  --prompt 'A sprite sheet of this character walking.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_spritesheet_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_spritesheet_lora --phase generate
```

Share or copy `outputs/klein_spritesheet_lora/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_spritesheet_lora --phase score --a100-judge
```

The accepted C500 run scored **0.460** on the same 50 samples as A100, which scored **0.482**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
