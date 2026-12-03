# Ghibli Zeroscope MotionDirector

Generate a 16-frame video on one A100 with the Ghibli checkpoint's VAE and its rank-16 spatial and temporal adapters. Both adapters use scale 0.7. The checkpoint's cached training latent supplies a 0.1 noise prior. Sampling uses FP16, 50 DDIM steps and CFG 30 at 512 × 512. [Checkpoint](https://huggingface.co/danhtran2mind/zeroscope_v2_576w-Ghibli-LoRA/tree/067e1293a9eb1b94d37b38ec335c1a8bb071276b) · [MotionDirector](https://github.com/showlab/MotionDirector/tree/01a0235c8141674330fd63e2a8ca5ad0dc75f9ff)

```bash
bash tianyi/models/ghibli_zeroscope_motiondirector/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/ghibli_zeroscope_motiondirector/swimmer.mp4
```

The A100 evaluation produced 15 decodable videos at 16 FPS. The mean across the 16 VBench dimensions was **0.665672**. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model ghibli_zeroscope_motiondirector
```
