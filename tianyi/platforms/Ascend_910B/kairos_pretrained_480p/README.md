# Kairos 4B 480p Pretrained on Ascend 910B

The runner downloads the [Kairos checkpoint](https://huggingface.co/ACERobotics/kairos-sensenova-4B-480P-pretrained), [Qwen2.5-VL AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ) and [Wan VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B). It generates 81 frames at 640 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/kairos_pretrained_480p/run.sh \
  --prompt 'A heron glides over a river' --seed 42 --output /outputs/kairos.mp4
```

Run the 15 [VBench](../../../../evaluation/vbench_t2v/) prompts and score all 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model kairos_pretrained_480p
```
