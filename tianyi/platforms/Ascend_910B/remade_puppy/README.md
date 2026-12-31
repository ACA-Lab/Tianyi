# Remade Puppy on Ascend 910B

The [Wan2.1 weights and Puppy LoRA](../../../models/remade_puppy/config.json) download from Hugging Face on first use. The runner appends `pu11y puppy effect` to your prompt and writes 49 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/remade_puppy/run.sh \
    --image /workspace/tianyi/models/remade_puppy/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.800599** on 910B and **0.797124** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_puppy
```
