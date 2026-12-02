# Blue Pencil v9b

Generate an image on one A100.

```sh
bash tianyi/models/blue_pencil_v9b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/blue_pencil_v9b/bench.png
```

The archived November 7 direct run loaded `blue_pencil-v9b.safetensors` with the SD 1.5 YAML, a separate CLIP text encoder and its tokenizer. It generated 512 × 512 images with 20 DDIM steps, guidance scale 7.5 and a seeded CUDA generator. [Model weights](https://huggingface.co/bluepen5805/blue_pencil/tree/2fb9a3946079ef6136339144315a8b210e42db88) · [Component revisions and sampler settings](config.json)

Run and score the complete 100-image benchmark.

```sh
python3 evaluation/geneval/evaluate.py --model blue_pencil_v9b
```

The archived run scored 79 of 80 single-object prompts and 9 of 20 two-object prompts correctly. The mean category accuracy is **0.71875**. [GenEval protocol](../../../evaluation/geneval/README.md)
