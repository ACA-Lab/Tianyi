# Show-1 SR1 on Ascend 910B

SR1 runs as part of the full Show-1 cascade. Accept the [DeepFloyd IF-II-L terms](https://huggingface.co/DeepFloyd/IF-II-L-v1.0) and sign in on the host with `hf auth login`. The first run downloads all [five checkpoints](../../../models/show_1_sr1/config.json) from Hugging Face. [Show-1](https://github.com/showlab/Show-1) and the upscaler are for non-commercial research.

```bash
bash tianyi/platforms/Ascend_910B/show_1_sr1/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/show-1.mp4
```

The 15 [VBench](../../../../evaluation/vbench_t2v/) clips each have 29 frames at 576 × 320 and 8 fps. The mean across 16 dimensions was **0.712949** on 910B and **0.699374** on A100.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model show_1_sr1
```
