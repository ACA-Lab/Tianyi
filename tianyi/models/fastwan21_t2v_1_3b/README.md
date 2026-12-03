# FastWan2.1 T2V-1.3B

Run the publisher’s native FastVideo DMD engine on one A100. The transformer uses 60 learned gate tensors and Video Sparse Attention with sparsity 0.8. Layers that require dense attention run PyTorch SDPA. The text encoder uses pinned CPU offload, and the sampler uses shift 8. The sampler uses the three timesteps 1000, 757 and 522, guidance 1 and a CPU seed. Each output has 81 frames at 848 × 480 and 16 fps. [Checkpoint](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers/tree/25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef) · [FastVideo source](https://github.com/hao-ai-lab/FastVideo/tree/d995516da00c24105aa841df1e690d3cd8a6c173) · [Inference settings](config.json)

```sh
bash tianyi/models/fastwan21_t2v_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fastwan21_t2v_1_3b/swimming.mp4
```

Run `M000649-t2v-346` produced 15 decodable videos. The mean over the 16 VBench dimensions was **0.705553**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fastwan21_t2v_1_3b
```
