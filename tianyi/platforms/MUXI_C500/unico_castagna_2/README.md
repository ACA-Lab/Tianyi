# Unico Castagna 2.0 on MetaX C500

Unico Castagna 2.0 is a Stable Diffusion 1.5 checkpoint for text-to-image
generation. The C500 launcher shares the A100 loader and uses the CLIP,
U-Net and VAE in the original checkpoint. Both platforms generate
512 × 512 images in FP16 with 50 PNDM steps, guidance 7.5 and CPU-seeded
noise. [Checkpoint](https://huggingface.co/Cinnamomo/unico/tree/ad38205c42728b92db3ff3771b9bf104aae87034/legacy)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/unico_castagna_2/run.sh \
  --prompt 'A bicycle beside a stone wall' --seed 42 \
  --output /outputs/unico_castagna_2/bicycle.png
```

Run the same 100 GenEval prompts and seeds used for the A100 reference.
With the same scoring pipeline, C500 scored **0.7125** and A100 scored
**0.74375**. The [GenEval protocol](../../../../evaluation/geneval/README.md)
describes the dataset and result files.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unico_castagna_2
```
