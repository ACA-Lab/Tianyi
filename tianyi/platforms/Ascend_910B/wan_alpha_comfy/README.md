# Wan-Alpha ComfyUI on Ascend 910B

The runner downloads the [Wan-Alpha weights](https://huggingface.co/htdong/Wan-Alpha_ComfyUI) and [base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) from Hugging Face. It writes a checkerboard preview and a ZIP of 33 transparent PNGs.

```bash
bash tianyi/platforms/Ascend_910B/wan_alpha_comfy/run.sh --prompt 'Colorful bubbles float through the air.' --seed 42 --output /outputs/bubbles.mp4
```

[VBench](../../../../evaluation/vbench_t2v/) scores the previews for 15 prompts across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan_alpha_comfy
```
