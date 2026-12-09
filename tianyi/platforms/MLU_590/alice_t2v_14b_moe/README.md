# Alice T2V 14B MoE on MLU590

Alice uses separate high- and low-noise experts with the Wan2.2 T2V scheduler, text encoder and VAE. It runs on one MLU590 with FP8 expert storage and BF16 compute. Idle model components are kept in CPU memory. The first run downloads the two six-shard experts and the base components at the same revisions as A100. [Alice weights](https://huggingface.co/gomirageai/Alice-T2V-14B-MoE/tree/29c581831c6adeaece43f9961bd60e9c191c5db1) · [Wan2.2 base](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

Run from the repository root with the shared `tianyi:mlu590-comfyui` image. Each video has 81 frames at 832 × 480 and 16 fps, with 30 UniPC steps and guidance 5.

```sh
tianyi/platforms/MLU_590/alice_t2v_14b_moe/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/alice.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model alice_t2v_14b_moe
```

The evaluation uses the same 15 prompts and seeds as A100 and reports the mean of 16 VBench dimensions. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
