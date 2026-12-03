# NVIDIA Wan2.2 T2V A14B NVFP4

The A100 run reconstructed the two experts in BF16 from NVIDIA’s NVFP4 checkpoint. The loader follows the archived conversion to unpack the two E2M1 values in each byte, then apply the FP8 block scale and FP32 tensor scale before casting to BF16. It stages one expert at a time in the Hugging Face cache and uses model CPU offload. [Published weights](https://huggingface.co/nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4/tree/ac69f2655787c3af65e1756d001303cd4a4daa46) · [Sampling settings](config.json)

```bash
bash tianyi/models/nvidia_wan22_t2v_a14b_nvfp4/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/nvidia_wan22_t2v_a14b_nvfp4/swimmer.mp4
```

Each of the 15 clips decoded to 81 frames at 832 × 480 and 16 FPS. The mean over 16 VBench dimensions was **0.713877**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model nvidia_wan22_t2v_a14b_nvfp4
```
