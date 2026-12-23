# NAI Anime V2 on A100

[NAI Anime V2](https://huggingface.co/NovelAI/nai-anime-v2/tree/e8a701f0c9fd2a152bf9c6d2f47b34d1a5acad56) generates anime illustrations. The first run downloads NovelAI’s UNet and VAE from Hugging Face and the Stable Diffusion 1.5 [text encoder and tokenizer](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc) from ModelScope.

NovelAI provides the weights for research and personal use under CreativeML Open RAIL-M and CC BY-NC-SA 4.0.

## Inference

The FP16 pipeline uses `clip_skip=1`, 50 DDIM steps and guidance 7.5 at 512 × 512.

```sh
bash tianyi/models/nai_anime_v2/run.sh --prompt 'a watercolor painting of a train' --seed 42 --output /outputs/train.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and a CPU generator with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 evaluation/geneval/evaluate.py --model nai_anime_v2
```
