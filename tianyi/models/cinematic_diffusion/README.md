# Cinematic Diffusion

The archived A100 run loaded the Diffusers version of Basunat’s Cinematic Diffusion. All 12 files used for inference, including the UNet, VAE and CLIP text encoder, match the pinned Diffusers mirror. It generated 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5, eta 0 and a seeded CUDA generator. [Model release](https://huggingface.co/ckpt/Cinematic-Diffusion/tree/b4025d22469ae21b605baa59f00acba62166989f) · [Original model release](https://huggingface.co/Basunat/Cinematic-Diffusion/tree/3c7f689540879f167c1f9a22ecb27ed27d40c69a) · [Generation settings](config.json)

```bash
bash tianyi/models/cinematic_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cinematic_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.64375**, with 79 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model cinematic_diffusion
```
