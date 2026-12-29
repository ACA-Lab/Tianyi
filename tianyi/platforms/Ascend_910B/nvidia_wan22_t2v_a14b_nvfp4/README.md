# NVIDIA Wan2.2 T2V A14B NVFP4 on Ascend 910B

The first run downloads [NVIDIA’s checkpoint](https://huggingface.co/nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4/tree/ac69f2655787c3af65e1756d001303cd4a4daa46). The loader unpacks one expert at a time to BF16 in the Hugging Face cache.

```bash
bash tianyi/platforms/Ascend_910B/nvidia_wan22_t2v_a14b_nvfp4/run.sh \
    --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model nvidia_wan22_t2v_a14b_nvfp4
```

On the same [15 VBench prompts](../../../../evaluation/vbench_t2v/), the mean across 16 dimensions was **0.713198** on 910B and **0.713877** on A100.
