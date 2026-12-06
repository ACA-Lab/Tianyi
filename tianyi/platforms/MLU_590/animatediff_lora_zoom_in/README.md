# AnimateDiff Motion LoRA Zoom In on MLU590

Zoom In applies a camera zoom toward the subject. It uses Realistic Vision V5.1, Motion Adapter v1.5.2 and the MSE VAE. The shared image downloads the weights from Hugging Face and runs 25 DDIM steps in FP16 on one MLU590. [LoRA](https://huggingface.co/guoyww/animatediff-motion-lora-zoom-in/tree/6a8aaab901694b3f9b6a1e5fb54d7e19bc4a3b0d) · [Inference settings](../../../models/animatediff_lora_zoom_in/config.json)

## Inference

Run from the repository root. The command writes a 512 × 512 MP4 with 16 frames at 10 fps.

```sh
bash tianyi/platforms/MLU_590/animatediff_lora_zoom_in/run.sh \
  --prompt 'A lighthouse on a rocky coast.' --seed 42 \
  --output /outputs/animatediff_lora_zoom_in/sample.mp4
```

## Evaluation

The evaluator uses 15 fixed VBench prompts. It scores three CLIP dimensions on MLU and the remaining dimensions on CPU in the shared image. The archived 16-dimension mean was **0.365455**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_lora_zoom_in
```

Videos and `vbench_metrics.json` are saved under `outputs/animatediff_lora_zoom_in/vbench-t2v15-mlu590/`.
