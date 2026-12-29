# FastWan2.2 TI2V-5B FullAttn on Ascend 910B

The first run downloads [FastWan2.2 FullAttn](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/tree/3e187042a324f6f5fb68fd22110a78725253de8f). Three DMD steps with PyTorch SDPA generate 121 frames at 1280×704 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/fastwan22_ti2v_5b_fullattn/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model fastwan22_ti2v_5b_fullattn
```

On the same 15 [VBench prompts](../../../../evaluation/vbench_t2v/), the mean across 16 dimensions was **0.691277** on 910B and **0.677905** on A100.
