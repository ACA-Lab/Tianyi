# Wan2.2 UnifiedReward Flex

Load the joint adapter into the high- and low-noise experts at strength 2 each. Each expert receives 640 adapter tensors. The original pipeline used model CPU offload and UniPC flow shift 4. Generation used 12 steps at CFG 4, yielding 9 frames at 448 × 256 and 8 FPS. [Checkpoint](https://huggingface.co/CodeGoat24/Wan2.2-T2V-A14B-UnifiedReward-Flex-lora/tree/bc8e0ffb4e7a6124ed5d00f7cc3447d057f056b4) · [Sampling settings](config.json)

```bash
bash tianyi/models/wan22_unifiedreward_flex/run.sh --prompt 'a bear in the water' --seed 42 --output /outputs/wan22_unifiedreward_flex/bear.mp4
```

All 15 archived clips decoded. Their mean over 16 VBench dimensions was **0.683506**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model wan22_unifiedreward_flex
```
