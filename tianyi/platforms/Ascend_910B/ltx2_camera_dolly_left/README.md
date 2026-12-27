# LTX-2 Camera Control Dolly Left on Ascend 910B

The runner downloads the [camera LoRA](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Left) and [LTX-2 weights](https://huggingface.co/Lightricks/LTX-2). Both sampling stages use the same seed. The output has 121 frames at 1024 × 640 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx2_camera_dolly_left/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_camera_dolly_left/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx2_camera_dolly_left
```
