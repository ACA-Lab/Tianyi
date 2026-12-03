# FastWan2.2 TI2V-5B FullAttn

Run the publisher’s native FastVideo DMD engine on one A100. On this A100, the requested FlashAttention backend selected PyTorch SDPA for full attention. CPU offload is enabled for UMT5. The full-attention run uses shift 5. The sampler uses the three timesteps 1000, 757 and 522, guidance 1 and a CPU seed. Each output has 121 frames at 1280 × 704 and 24 fps. [Checkpoint](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/tree/3e187042a324f6f5fb68fd22110a78725253de8f) · [FastVideo source](https://github.com/hao-ai-lab/FastVideo/tree/e90be598e56138af5c82590f0d72f6fa2dfce400) · [Inference settings](config.json)

```sh
bash tianyi/models/fastwan22_ti2v_5b_fullattn/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fastwan22_ti2v_5b_fullattn/swimming.mp4
```

Run `M000650-t2v-08` produced 15 decodable videos. The mean over the 16 VBench dimensions was **0.677905**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fastwan22_ti2v_5b_fullattn
```
