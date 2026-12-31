# I2VGen-XL on Ascend 910B

The runner downloads [I2VGen-XL](https://huggingface.co/ali-vilab/i2vgen-xl) and generates 16 frames at 448 × 256 and 8 fps.

```sh
bash tianyi/platforms/Ascend_910B/i2vgen_xl/run.sh --image /workspace/tianyi/models/i2vgen_xl/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) pairs scored 0.733267 on 910B and 0.754091 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model i2vgen_xl
```
