# Allegro TI2V on Ascend 910B

[Allegro TI2V](https://huggingface.co/rhymes-ai/Allegro-TI2V/tree/eaac4927c4f42eb20cd21d0c2c4e58a8af34cd62) animates a first frame into an 88-frame clip at 1280 × 720 and 15 fps.
The transformer, T5 encoder and FP32 VAE stay on one NPU.

```sh
tianyi/platforms/Ascend_910B/allegro_ti2v/run.sh --image /workspace/tianyi/models/allegro_ti2v/bear.jpg --prompt 'a brown bear in the water' --seed 42 --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model allegro_ti2v
```

The mean over ten [VBench I2V dimensions](../../../../evaluation/vbench_i2v/) was **0.738767** across 15 clips (A100 **0.737369**).
