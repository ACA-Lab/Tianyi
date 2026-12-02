# RPG v4

Generate one image on an A100.

```sh
bash tianyi/models/rpg_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rpg_v4/bench.png
```

The archived run loaded `RPG-V4-Model-Download/RPG-v4.safetensors` in FP16 using the SD 1.5 YAML, the checkpoint's VAE and a separate CLIP text encoder and tokenizer. Generation uses a CUDA random generator, 512 × 512 images, 20 DDIM steps and guidance scale 7.5. [Model weights](https://huggingface.co/Anashel/rpg/tree/e3674bda6439556247b07e088010ab8f609e7d6b) · [Component revisions and sampler settings](config.json)

Run all 100 prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model rpg_v4
```

The November 7 run scored 79/80 single-object prompts and 9/20 two-object prompts correctly. The mean category accuracy was **0.71875**. [GenEval protocol](../../../evaluation/geneval/README.md)
