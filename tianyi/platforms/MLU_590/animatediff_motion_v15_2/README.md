# AnimateDiff Motion Adapter v1.5-2 on MLU590

[AnimateDiff v1.5-2](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-2/tree/6167b88ffe39b4441fdf2113e77b99a6f56b7906)
adds motion to Realistic Vision V5.1. This version uses the EMA VAE
and generates 16 frames at 512 × 512 and 8 fps.

## Inference

Run from the repository root. The launcher downloads the base model,
motion adapter and VAE from the [pinned Hugging Face revisions](../../../models/animatediff_motion_v15_2/config.json).
Both platforms use FP32, 25 DDIM steps, guidance 7.5 and a
CPU generator. The MLU runs one model component at a time.

```bash
bash tianyi/platforms/MLU_590/animatediff_motion_v15_2/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/animatediff_motion_v15_2/sample.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_motion_v15_2
```

The [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
generates 15 clips with seeds 42–56 and scores them on CPU. The mean
across 16 dimensions was **0.746630** on MLU590 and **0.747763** on A100.
