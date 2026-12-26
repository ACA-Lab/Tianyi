# AnimateDiff Motion LoRA Zoom Out on MLU590

Zoom Out widens the view around the subject. It uses Realistic Vision V5.1, Motion Adapter v1.5.2 and the MSE VAE. The shared image downloads the weights from Hugging Face and runs 25 DDIM steps in FP16 on one MLU590. [LoRA](https://huggingface.co/guoyww/animatediff-motion-lora-zoom-out/tree/68f1d1832ed2ab77a635dc19c60a260fb6bc3fda) · [Inference settings](../../../models/animatediff_lora_zoom_out/config.json)

## Inference

Run from the repository root. The command writes a 512 × 512 MP4 with 16 frames at 10 fps.

```sh
bash tianyi/platforms/MLU_590/animatediff_lora_zoom_out/run.sh \
  --prompt 'A cabin beside a mountain lake.' --seed 42 \
  --output /outputs/animatediff_lora_zoom_out/sample.mp4
```

## Evaluation

The evaluator uses 15 fixed VBench prompts. It scores three CLIP dimensions on MLU and the remaining dimensions on CPU in the shared image. The archived 16-dimension mean was **0.364245**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_lora_zoom_out
```

Videos and `vbench_metrics.json` are saved under `outputs/animatediff_lora_zoom_out/vbench-t2v15-mlu590/`.
