# Dreamlike Anime 1.0 on MLU590

Dreamlike Anime 1.0 is a Stable Diffusion 1.5 checkpoint for anime illustrations. The launcher downloads the pinned Diffusers checkpoint and uses the A100 GenEval settings of 512 × 512, FP16, 25 DDIM steps and guidance 7.5. The negative prompt is shared with A100. Initial noise uses a Philox approximation of the CUDA generator. [Checkpoint](https://huggingface.co/dreamlike-art/dreamlike-anime-1.0/tree/dd5f188f512fc922786abf5efcec25d5f807dd1e)

## Inference

```sh
tianyi/platforms/MLU_590/dreamlike_anime_1_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreamlike_anime_1_0
```

On the same 100 GenEval prompts, MLU590 scored 0.7375 and A100 scored 0.73125.
