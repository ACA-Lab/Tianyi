# Ghibli Zeroscope MotionDirector on MLU590

This checkpoint adds spatial and temporal LoRAs to Zeroscope v2 576w. Both platforms use LoRA scale 0.7, 50 DDIM steps, guidance 30 and 16 frames at 512×512 and 16 fps. The pipeline blends the cached reference latents with seeded noise before denoising. [Base model](https://huggingface.co/cerspense/zeroscope_v2_576w/tree/6963642a64dbefa93663d1ecebb4ceda2d9ecb28) · [Adapters and reference latents](https://huggingface.co/danhtran2mind/zeroscope_v2_576w-Ghibli-LoRA/tree/067e1293a9eb1b94d37b38ec335c1a8bb071276b)

```bash
bash tianyi/platforms/MLU_590/ghibli_zeroscope_motiondirector/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ghibli_zeroscope/sample.mp4
```

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ghibli_zeroscope_motiondirector
```

The evaluation scores 15 clips across the 16 original VBench dimensions. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)
