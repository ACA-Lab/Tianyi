# AnimateDiff Motion LoRA Pan Left on MLU590

Pan Left adds a leftward camera pan to text-to-video clips. It uses Realistic Vision V5.1, Motion Adapter v1.5.2 and the MSE VAE. The shared image downloads the weights from Hugging Face and runs 25 DDIM steps in FP16 on one MLU590. [LoRA](https://huggingface.co/guoyww/animatediff-motion-lora-pan-left/tree/57c8d50da6d779dd5c3135ad16fcb86eb1ef158f) · [Inference settings](../../../models/animatediff_lora_pan_left/config.json)

## Inference

Run from the repository root. The command writes a 512 × 512 MP4 with 16 frames at 10 fps.

```sh
bash tianyi/platforms/MLU_590/animatediff_lora_pan_left/run.sh \
  --prompt 'A quiet street lined with trees.' --seed 42 \
  --output /outputs/animatediff_lora_pan_left/sample.mp4
```

## Evaluation

The evaluator uses 15 fixed VBench prompts. It scores three CLIP dimensions on MLU and the remaining dimensions on CPU in the shared image. The archived 16-dimension mean was **0.386431**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_lora_pan_left
```

Videos and `vbench_metrics.json` are saved under `outputs/animatediff_lora_pan_left/vbench-t2v15-mlu590/`.
