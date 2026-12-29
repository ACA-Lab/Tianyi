# Wan2.2 UnifiedReward-Flex on Ascend 910B

[UnifiedReward-Flex](https://huggingface.co/CodeGoat24/Wan2.2-T2V-A14B-UnifiedReward-Flex-lora) runs at scale 2.0 on both [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) experts. The 12-step sampler generates nine frames at 448 × 256 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_unifiedreward_flex/run.sh --prompt 'a bear in the water' --seed 42 --output /outputs/bear.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.684667** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan22_unifiedreward_flex
```
