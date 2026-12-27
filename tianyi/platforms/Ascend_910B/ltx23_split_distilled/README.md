# LTX-2.3 Split Distilled on Ascend 910B

The runner downloads the [split LTX-2.3 weights](https://huggingface.co/vantagewithai/LTX-2.3-Split) and [Gemma 3](https://huggingface.co/Comfy-Org/ltx-2). Each image produces a 33-frame clip at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_split_distilled/run.sh --image /workspace/tianyi/models/ltx23_split_distilled/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/bear.mp4
```

Run [VBench I2V](../../../../evaluation/vbench_i2v/) on the 15 reference images.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_split_distilled
```
