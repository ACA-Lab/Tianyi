# LTX 2.3 Dev GGUF on Ascend 910B

The runner downloads the [Q4_K_M transformer](https://huggingface.co/QuantStack/LTX-2.3-GGUF) and [supporting weights](../../../models/ltx23_dev_gguf/config.json). It generates 33 frames at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_dev_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_dev_gguf/swimmer.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_dev_gguf
```
