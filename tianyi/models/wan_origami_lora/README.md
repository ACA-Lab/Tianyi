# Origami Wan LoRA

Apply the adapter to Wan2.1 14B on one A100. The A100 run prefixed each prompt with `origami, `, used an FP32 VAE with a BF16 backbone and selected a UniPC flow shift of 5. The pipeline's 50-step default and CFG 5 produced 81 frames at 720 × 480 and 16 FPS. [Checkpoint](https://huggingface.co/shauray/Origami_WanLora/tree/698ea6952da38438a55112ab51fea0f5a53556bc) · [Sampling settings](config.json)

```bash
bash tianyi/models/wan_origami_lora/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/wan_origami_lora/swimmer.mp4
```

The mean across all 16 VBench dimensions was **0.724336** on the 15 archived videos. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model wan_origami_lora
```
