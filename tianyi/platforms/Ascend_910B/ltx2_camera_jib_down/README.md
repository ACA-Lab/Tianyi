# LTX-2 Camera Control Jib Down on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Down) and generates 65 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx2_camera_jib_down/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_camera_jib_down/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx2_camera_jib_down
```
