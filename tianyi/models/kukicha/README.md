# Kukicha

Generate one image on an A100.

```sh
bash tianyi/models/kukicha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kukicha/bench.png
```

The archived run loaded `HoloKukiv2.2-fp16.safetensors` in FP16 using the SD 1.5 YAML, the checkpoint's VAE and a separate CLIP text encoder and tokenizer. Generation uses a CUDA random generator, 512 × 512 images, 20 DDIM steps and guidance scale 7.5. [Model weights](https://huggingface.co/Aotsuyu/Kukicha/tree/a7506e143e5908e051c8def040c153f47924a862) · [Component revisions and sampler settings](config.json)

Run all 100 prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model kukicha
```

The November 7 run scored 75/80 single-object prompts and 6/20 two-object prompts correctly. The mean category accuracy was **0.61875**. [GenEval protocol](../../../evaluation/geneval/README.md)
