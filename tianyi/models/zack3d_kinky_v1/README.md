# Zack3D Kinky v1

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Zack3D/Zack3D_Kinky-v1/tree/2f8d9ed817d1bdf30efbd6ee57206f408694d62e) · [Generation settings](config.json)

```bash
bash tianyi/models/zack3d_kinky_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/zack3d_kinky_v1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.73125**, with 77 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model zack3d_kinky_v1
```
