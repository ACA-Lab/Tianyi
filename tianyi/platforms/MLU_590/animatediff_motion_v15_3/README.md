# AnimateDiff Motion Adapter v1.5-3 on MLU590

[AnimateDiff v1.5-3](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3/tree/2e8139b1d1269fd8a21deb96ad19455e187692eb)
adds motion to Realistic Vision V5.1. This version uses the MSE VAE
and generates 16 frames at 384 × 384 and 10 fps.

## Inference

Run from the repository root. The launcher downloads the base model,
motion adapter and VAE from the [pinned Hugging Face revisions](../../../models/animatediff_motion_v15_3/config.json).
Both platforms use FP16, 25 Euler Ancestral steps, guidance 7.5 and a
CPU generator. The MLU runs one model component at a time.

```bash
bash tianyi/platforms/MLU_590/animatediff_motion_v15_3/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/animatediff_motion_v15_3/sample.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_motion_v15_3
```

The [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
generates 15 clips with seeds 42–56 and scores them on CPU. The mean
across 16 dimensions was **0.650170** on MLU590 and **0.652487** on A100.
