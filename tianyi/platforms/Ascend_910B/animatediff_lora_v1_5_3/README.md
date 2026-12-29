# AnimateDiff Motion LoRA v1.5.3 on Ascend 910B

The [v1.5-3 LoRA](https://huggingface.co/guoyww/animatediff-motion-lora-v1-5-3) runs at scale 1 with [Motion Adapter v1.5-3](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3). It generates 16 frames at 512 × 512 and 6.25 fps in 25 DDIM steps.

```bash
bash tianyi/platforms/Ascend_910B/animatediff_lora_v1_5_3/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.699155** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model animatediff_lora_v1_5_3
```
