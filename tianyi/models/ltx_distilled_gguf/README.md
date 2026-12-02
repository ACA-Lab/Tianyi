# LTX 2.3 Distilled Q6_K

Generate 121 frames at 768 × 512 and 24 fps on one A100.

```sh
bash tianyi/models/ltx_distilled_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_distilled_gguf/swimmer.mp4
```

The city96 GGUF loader runs the Q6_K transformer. The LTX 2.3 distilled checkpoint supplies the VAE and text projection, and the Gemma encoder embeds the prompt. The original workflow generated both video and audio using eight Euler ancestral CFG++ steps, manual sigmas and CFG 1. [Quantized checkpoint](https://huggingface.co/Abiray/LTX-2.3-22B-DISTILLED-1.1-GGUF/tree/4210fd6e7f91c71b7e1eb9d4feba9e4fda240df4) · [Workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx_distilled_gguf
```

The archived evaluation decoded all 15 videos and scored **0.644847** across 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)
