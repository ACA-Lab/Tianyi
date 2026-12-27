# LTX 2.3 Distilled Q6_K on Ascend 910B

The runner downloads the [GGUF transformer](https://huggingface.co/Abiray/LTX-2.3-22B-DISTILLED-1.1-GGUF) and [supporting weights](../../../models/ltx_distilled_gguf/config.json). It generates 121 frames at 768 × 512 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx_distilled_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_distilled_gguf/swimmer.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx_distilled_gguf
```
