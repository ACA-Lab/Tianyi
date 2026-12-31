# CogVideoX1.5-5B I2V on Ascend 910B

The first run downloads [CogVideoX1.5-5B I2V](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/tree/46c90528707aebbe69066390b4fe7e7d24c9c2a4) from Hugging Face. The [example image](../../../models/zai_cogvideox_15_5b_i2v/bear.jpg) produces 81 frames at 1360 × 768 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/zai_cogvideox_15_5b_i2v/run.sh \
    --image /workspace/tianyi/models/zai_cogvideox_15_5b_i2v/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.802508** on 910B and **0.779962** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model zai_cogvideox_15_5b_i2v
```
