# Cine Aesthetic on MLU590

[Cine Aesthetic](https://huggingface.co/mgwr/Cine-Aesthetic/tree/5295cc0ff8bb6f05a2ede74be4750adfaafc10ac) is a FLUX.1-dev LoRA for cinematic images. The launcher downloads the pinned adapter and [FLUX.1-dev weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev). Model offload keeps idle components in host memory and moves each component to the MLU for inference.

## Inference

```sh
bash tianyi/platforms/MLU_590/mgwr_cine_aesthetic/run.sh --prompt 'a cinematic shot of a bench in the rain' --seed 42 --output /outputs/mgwr_cine_aesthetic/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mgwr_cine_aesthetic
```

Both platforms use BF16, 512 × 512 output, 20 steps and guidance 3.5. The archived GenEval scores over 100 prompts were 0.81875 on MLU590 and 0.84375 on A100.
