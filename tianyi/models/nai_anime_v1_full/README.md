# NAI Anime v1 Full on A100

[NAI Anime v1 Full](https://huggingface.co/NovelAI/nai-anime-v1-full/tree/f25b77fd9f1772b5cd875ce012db2c7fa05b9744) generates anime illustrations. The first run downloads NovelAI’s UNet and VAE from Hugging Face and the Stable Diffusion 1.4 [text encoder and tokenizer](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4/files?Revision=efa30f2fa1e5c6a8ab652a9950eca66de4db953e) from ModelScope.

## Inference

The FP16 pipeline uses `clip_skip=2`, 20 DDIM steps and guidance 7.5 at 512 × 512.

```sh
bash tianyi/models/nai_anime_v1_full/run.sh --prompt 'a watercolor painting of a train' --seed 42 --output /outputs/train.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and a CUDA generator with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 evaluation/geneval/evaluate.py --model nai_anime_v1_full
```
