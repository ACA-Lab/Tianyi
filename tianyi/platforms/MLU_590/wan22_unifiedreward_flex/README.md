# Wan2.2 UnifiedReward Flex on MLU590

UnifiedReward Flex is a text-to-video LoRA for Wan2.2 A14B. It adapts
both denoisers. The high-noise expert sets the scene and the low-noise
expert refines the details. Both use strength 2.0.

## Inference

Run from the repository root. The first run downloads
[Wan2.2 A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)
and the [joint LoRA](https://huggingface.co/CodeGoat24/Wan2.2-T2V-A14B-UnifiedReward-Flex-lora/tree/bc8e0ffb4e7a6124ed5d00f7cc3447d057f056b4).

```bash
bash tianyi/platforms/MLU_590/wan22_unifiedreward_flex/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/wan22_unifiedreward_flex/swimmer.mp4
```

The [shared settings](../../../models/wan22_unifiedreward_flex/config.json)
produce 9 frames at 448 × 256 and 8 fps. The MLU runs 12 UniPC steps
with guidance 4 and flow shift 4. The CPU holds inactive components and
solves the 2 × 2 coefficient systems.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_unifiedreward_flex
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores 15 clips
on CPU. The 16-dimension mean was **0.684216** on MLU590 and **0.683506**
on A100.
