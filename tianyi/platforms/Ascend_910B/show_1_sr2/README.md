# Show-1 SR2 on Ascend 910B

SR2 is the final stage of the [five-stage Show-1 pipeline](../../../models/show_1_sr1/config.json). Accept the [DeepFloyd IF-II-L terms](https://huggingface.co/DeepFloyd/IF-II-L-v1.0) and run `hf auth login` on the host. The first run downloads the checkpoints from Hugging Face. [Show-1](https://github.com/showlab/Show-1) and the upscaler are for non-commercial research.

```bash
bash tianyi/platforms/Ascend_910B/show_1_sr2/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/show-1.mp4
```

The [VBench](../../../../evaluation/vbench_t2v/) run produced 15 clips of 29 frames at 576 × 320 and 8 fps. The mean across 16 dimensions was **0.712949** on 910B and **0.699374** on A100.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model show_1_sr2
```
