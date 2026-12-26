# Wan2.2 T2V A14B on MLU590

Wan2.2 A14B generates 720p video from a text prompt. Both denoisers use TorchAO INT8 weight-only quantization in groups of 128. The VAE decodes in FP32. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

## Inference

The 40-step UniPC schedule uses guidance 4 for high noise and 3 for low noise. One MLU590 generates 81 frames at 1280 × 720 with a seeded CPU generator. Idle components stay in host memory.

```sh
bash tianyi/platforms/MLU_590/wan22_t2v_a14b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b/sample.mp4
```

## VBench

The exporter rounds pixels to the nearest byte and writes 15 H.264 clips at 16 fps with quality 8. VBench scores CLIP on the MLU590 and reports the mean over the [16 VBench dimensions](../../../../evaluation/vbench_t2v/README.md).

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_t2v_a14b
```
