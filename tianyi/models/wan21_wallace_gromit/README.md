# Wan2.1 Wallace and Gromit

The adapter adds a clay stop-motion style to Wan2.1 T2V 14B. The inference script prefixes the prompt with `walgro style,` and merges the 400 rank-32 LoRA pairs before sharding the transformer over four A100s. FSDP offloads the shards to CPU. [Adapter](https://huggingface.co/Cseti/wan-14b-wallace_and_gromit-style-lora-v1/tree/c2d87b8f5e937070359506ed3f316420a0526be3) · [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
bash tianyi/models/wan21_wallace_gromit/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_wallace_gromit/sample.mp4
```

Run `M000424-t2v-267` generated 81 frames at 1280 × 720 and 8 fps with 50 UniPC steps, guidance 5 and shift 5. The 15 frozen prompts used seeds 42 through 56. All 15 videos decoded, and the 16-dimension VBench mean was **0.662169**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_wallace_gromit
```
