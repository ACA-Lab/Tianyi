# NVIDIA Wan2.2 T2V A14B FP8

The A100 run reconstructed the two experts in BF16 from NVIDIA’s FP8 checkpoint. The loader follows the archived conversion to multiply each FP8 linear weight by its stored FP32 scale before casting to BF16. It stages one expert at a time in the Hugging Face cache and uses model CPU offload. [Published weights](https://huggingface.co/nvidia/Wan2.2-T2V-A14B-Diffusers-FP8/tree/e687a84fbbd5bc3614753d436de8a9eb78e2043e) · [Sampling settings](config.json)

```bash
bash tianyi/models/nvidia_wan22_t2v_a14b_fp8/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/nvidia_wan22_t2v_a14b_fp8/swimmer.mp4
```

Each of the 15 clips decoded to 17 frames at 832 × 480 and 16 FPS. The mean over 16 VBench dimensions was **0.732407**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model nvidia_wan22_t2v_a14b_fp8
```
