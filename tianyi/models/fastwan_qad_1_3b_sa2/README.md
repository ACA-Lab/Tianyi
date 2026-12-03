# FastWan QAD 1.3B SA2

The archived A100 run combines the QAD transformer and Wan2.1 1.3B base components with BF16 PyTorch SDPA. It uses three steps, guidance 1, flow shift 3 and the native Wan decoder to generate 17 frames at 832 × 480 and 24 fps. The authors’ RTX 5090 configuration uses NVFP4 and SageAttention2++. [FastVideo model card](https://huggingface.co/FastVideo/FastWan-QAD-1.3B-SA2) · [FastVideo source](https://github.com/hao-ai-lab/FastVideo/tree/e90be598e56138af5c82590f0d72f6fa2dfce400) · [Wan base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)

The archived revision was `e2eefdbc5d2f941151581a126050f80060974500`. The public revision pinned in the configuration provides the same transformer, SHA-256 `b78de91511abab513350c3b5f15f3633e8662c9ad653e27c64996b6ae5580243`. [Public checkpoint](https://huggingface.co/FastVideo/FastWan-QAD-1.3B-SA2/blob/112c08946e8d52fabadb1a6b7c07be593ad6aa1f/transformer/diffusion_pytorch_model.safetensors)

```sh
bash tianyi/models/fastwan_qad_1_3b_sa2/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fastwan_qad_1_3b_sa2/swimming.mp4
```

Run `M000648-fastwan-qad15-20261123` generated and decoded one video for each of the 15 frozen prompts (seeds 42–56). It scored **0.710062** on `vbench_macro_mean_16_proxy_15prompts_17f_3step_a100_sdpa`, the unweighted mean of 16 VBench dimensions on this A100 protocol. The measured scene score was zero. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fastwan_qad_1_3b_sa2
```
