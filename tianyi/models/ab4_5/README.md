# AB4.5

Generate one image on an A100.

```sh
bash tianyi/models/ab4_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ab4_5/bench.png
```

The archived run loaded `AB4.5-v1.0-fp16.safetensors` in FP16 using the SD 1.5 YAML, the checkpoint's VAE and a separate CLIP text encoder and tokenizer. Generation uses a CUDA random generator, 512 × 512 images, 30 KDPM2 ancestral steps with Karras sigmas, guidance scale 8 and CLIP skip 1. [Model weights](https://huggingface.co/aioe/AB4.5_AC0.2/tree/eefa5b2fc8779beb5e225df8c3dec7785d99b30c) · [Component revisions and sampler settings](config.json)

Run all 100 prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model ab4_5
```

The November 7 run scored 80/80 single-object prompts and 8/20 two-object prompts correctly. The mean category accuracy was **0.7**. [GenEval protocol](../../../evaluation/geneval/README.md)
