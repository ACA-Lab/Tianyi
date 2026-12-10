# FastWan2.1 T2V-1.3B on MLU590

FastWan generates 81 frames at 848 × 480 and 16 fps. The native FastVideo DMD pipeline uses the publisher’s Video Sparse Attention kernels and 60 learned gates. Its three denoising steps run at timesteps 1000, 757 and 522. This port keeps the text encoder resident on the MLU and computes the scheduler’s FP64 clean-latent expression on the CPU. [Checkpoint](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers/tree/25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef)

```sh
bash tianyi/platforms/MLU_590/fastwan21_t2v_1_3b/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/fastwan.mp4
```

The shared VBench evaluator scores 15 clips across 16 dimensions. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fastwan21_t2v_1_3b
```
