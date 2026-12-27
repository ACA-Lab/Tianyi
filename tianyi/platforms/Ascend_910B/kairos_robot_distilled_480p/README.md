# Kairos Robot 4B 480p Distilled on Ascend 910B

The runner downloads the [Kairos checkpoint](https://huggingface.co/ACERobotics/kairos-sensenova-robot-4B-480P-distilled), [Qwen2.5-VL AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ) and [Wan VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B). It generates 81 frames at 640 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/kairos_robot_distilled_480p/run.sh \
  --prompt 'A robot arm picks up a red block' --seed 42 --output /outputs/kairos.mp4
```

Run the 15 [VBench](../../../../evaluation/vbench_t2v/) prompts and score all 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model kairos_robot_distilled_480p
```
