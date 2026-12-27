# Vantage LTX-2.3 Dev Q4_K_M on Ascend 910B

The runner downloads the [Vantage transformer](https://huggingface.co/vantagewithai/LTX-2.3-GGUF) and [supporting weights](../../../models/vantage_ltx23_dev_q4/config.json). Each prompt produces a 576 × 320 clip with audio at 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/vantage_ltx23_dev_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vantage_ltx23_dev_q4/sample.mp4
```

Score the 33 video frames for each of 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model vantage_ltx23_dev_q4
```
