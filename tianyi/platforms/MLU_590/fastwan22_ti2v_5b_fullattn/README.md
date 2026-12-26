# FastWan2.2 TI2V-5B FullAttn on MLU590

FastWan2.2 uses the native FastVideo DMD pipeline with full attention through PyTorch SDPA on MLU590. The text-to-video workflow generates 121 frames at 1280 × 704 and 24 fps from three denoising steps. The MLU port keeps the scheduler’s original FP64 clean-latent calculation on the CPU and follows the verified UMT5 offload policy. [Checkpoint](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/tree/3e187042a324f6f5fb68fd22110a78725253de8f)

```sh
bash tianyi/platforms/MLU_590/fastwan22_ti2v_5b_fullattn/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fastwan22.mp4
```

The shared VBench evaluator scores the 15 benchmark clips across 16 dimensions. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fastwan22_ti2v_5b_fullattn
```
