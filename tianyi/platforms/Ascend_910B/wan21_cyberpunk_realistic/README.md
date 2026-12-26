# Wan2.1 Cyberpunk Realistic LoRA on Ascend 910B

The [Cyberpunk Realistic LoRA](https://huggingface.co/fofr/wan-14b-cyberpunk-realistic/tree/ffd831435c495c94cef8004d80adfd2bac5d12d7) produces 17 frames at 832 × 480 and 8 fps. The runner saves lossless FFV1 video in Matroska.

```bash
bash tianyi/platforms/Ascend_910B/wan21_cyberpunk_realistic/run.sh --image /workspace/tianyi/models/wan21_cyberpunk_realistic/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_cyberpunk_realistic/sample.mkv
```

Run the [VBench I2V proxy](../../../../evaluation/vbench_i2v/) with one clip per prompt and score the 15 clips on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_cyberpunk_realistic
```
