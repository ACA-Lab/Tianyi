# SEmix V1 B on MLU590

SEmix V1 B is a Stable Diffusion 1.5 image checkpoint. Both platforms use the same 512×512 resolution, 50 DDIM steps, guidance scale 7.5 and CPU-seeded noise. The text encoder and U-Net run in FP16. The VAE decodes in FP32. [Checkpoint](https://huggingface.co/Deyo/SEmix/tree/a6d6d9288f88c84b82ee41815419e9ab60154ccc)

```bash
bash tianyi/platforms/MLU_590/semix_v1_b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/semix_v1_b/bench.png
```

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model semix_v1_b
```

The evaluation uses the original 100 GenEval prompts and the shared CPU judge. [Evaluation protocol](../../../../evaluation/geneval/README.md)
