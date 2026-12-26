# Alice T2V 14B MoE

Alice supplies separate high- and low-noise experts for Wan2.2 text-to-video generation. C500 and A100 load the same experts with FP8 storage, BF16 compute, and model CPU offload. The Wan2.2 base provides the text encoder, tokenizer, VAE, and scheduler. [Alice weights](https://huggingface.co/gomirageai/Alice-T2V-14B-MoE/tree/29c581831c6adeaece43f9961bd60e9c191c5db1) · [Wan2.2 base](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the weights from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/alice_t2v_14b_moe/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/alice.mp4
```

Each run produces 81 frames at 832 × 480 and 16 fps, with 30 steps and guidance 5. The separate CPU evaluator scores 15 VBench prompts with seeds 42–56. The archived scores were 0.714155 on C500 and 0.715882 on A100. [Frozen prompts and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model alice_t2v_14b_moe
```
