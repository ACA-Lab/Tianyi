# LTX-2.3 10Eros v1 FP8 Split on Ascend 910B

The runner downloads the [10Eros checkpoints](https://huggingface.co/vantagewithai/LTX2.3-10Eros-Split) and [Gemma 3](https://huggingface.co/Comfy-Org/ltx-2). Each image produces a 33-frame clip at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx_10eros_v1_split/run.sh --image /workspace/tianyi/models/ltx_10eros_v1_split/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/bear.mp4
```

Run [VBench I2V](../../../../evaluation/vbench_i2v/) on the 15 reference images.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx_10eros_v1_split
```
