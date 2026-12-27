# Sulphur 2 Q4_K_M (aman5g) on Ascend 910B

The runner downloads the [GGUF transformer](https://huggingface.co/aman5g/Sulphur-2-base-GGUF) and [supporting weights](../../../models/sulphur_2_q4_k_m/config.json). It generates 241 frames at 1344 × 768 and 24 fps. The first stage uses the requested seed and the second uses 42.

```sh
bash tianyi/platforms/Ascend_910B/sulphur_2_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur_2_q4_k_m/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model sulphur_2_q4_k_m
```
