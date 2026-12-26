# LTX-2.3 MergeGreen IC-LoRA on MLU590

[MergeGreen](https://huggingface.co/siraxe/MergeGreen_IC-lora_ltx2.3) connects two shots. It keeps 16 frames at each end of a 97-frame input window and fills the 65 frames between them. The launcher downloads the [four pinned weights](../../../models/ltx23_mergegreen/config.json) from Hugging Face.

## Inference

Place a video with at least 97 frames in `outputs/input.mp4`. The [ComfyUI workflow](../../../models/ltx23_mergegreen/workflow.json) uses eight Euler ancestral steps and a MergeGreen strength of 0.9. One MLU590 runs the denoiser. The VAE runs on CPU, as on A100.

```bash
bash tianyi/platforms/MLU_590/ltx23_mergegreen/run.sh \
  --video /outputs/input.mp4 --prompt 'Connect the beginning and ending smoothly' \
  --seed 42 --output /outputs/bridge.mp4
```

## Evaluation

The [transition test](../../../../evaluation/vcbench_transition/README.md) uses five VC-Bench clips with seeds 82–86. It measures the mean absolute error in RGB changes over 330 frame pairs. Lower is better.

```bash
python3 evaluation/vcbench_transition/evaluate_MLU590.py --model ltx23_mergegreen
```
