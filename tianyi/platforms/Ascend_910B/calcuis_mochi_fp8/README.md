# Calcuis Mochi FP8 on Ascend 910B

The first run downloads the [FP8 transformer, T5 encoder and VAE](https://huggingface.co/calcuis/mochi/tree/54a99c5a80694efcb29b454cf2e1c731682b8a85).
The [workflow](../../../models/calcuis_mochi_fp8/workflow.json) generates 25 frames at 512 × 512 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/calcuis_mochi_fp8/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model calcuis_mochi_fp8
```
