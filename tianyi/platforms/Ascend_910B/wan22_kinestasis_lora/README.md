# Wan2.2 Kinestasis LoRA on Ascend 910B

The first run downloads [Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7) and the [Kinestasis LoRA](https://huggingface.co/Cseti/wan2.2-14B-Kinestasis_concept-lora-v1/tree/6673353d321ae6eb2fdd82fc1df826635a48c56e). Only the high-noise expert uses the LoRA, at scale 0.9.

```bash
bash tianyi/platforms/Ascend_910B/wan22_kinestasis_lora/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan22_kinestasis_lora
```

On the same 15 [VBench prompts](../../../../evaluation/vbench_t2v/), the mean across 16 dimensions was **0.681674** on 910B and **0.682324** on A100.
