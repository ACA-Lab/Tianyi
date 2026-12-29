# CogVideoX-5B I2V on Ascend 910B

The first run downloads [CogVideoX-5B I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V/tree/a6f0f4858a8395e7429d82493864ce92bf73af11) from Hugging Face. The [example image](../../../models/zai_cogvideox_5b_i2v/bear.jpg) produces 49 frames at 720 × 480 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/zai_cogvideox_5b_i2v/run.sh \
    --image /workspace/tianyi/models/zai_cogvideox_5b_i2v/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.869992** on 910B and **0.868582** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model zai_cogvideox_5b_i2v
```
