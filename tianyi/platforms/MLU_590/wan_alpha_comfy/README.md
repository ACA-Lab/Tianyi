# Wan-Alpha on MLU590

[Wan-Alpha](https://huggingface.co/htdong/Wan-Alpha_ComfyUI) generates video with
a transparent background. Its two VAEs decode color and opacity separately.
The [A100 workflow](../../../models/wan_alpha_comfy/workflow.json) uses four
UniPC steps at 832 × 480, CFG 1 and shift 5.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and
run from the repository root. The first run downloads Wan2.1 T2V 14B, UMT5,
the LightX2V and Wan-Alpha LoRAs and both VAEs from Hugging Face.

```bash
tianyi/platforms/MLU_590/wan_alpha_comfy/run.sh \
    --prompt 'Colorful bubbles float through the air.' --seed 42 --output /outputs/bubbles.mp4
```

`bubbles.mp4` previews 33 frames on a checkerboard at 16 fps.
`bubbles.zip` contains the transparent PNG frames.

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores the MP4 previews
for 15 prompts with seeds 42–56. The 16-dimension mean was **0.613104** on
MLU590 and **0.618896** on A100. The MLU590 run used the CPU for scoring.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan_alpha_comfy
```

MLU590 used TF32 for convolutions only. The A100 sampler did not log its
TF32 settings, so the comparison assumes the PyTorch 2.6.0 defaults.
