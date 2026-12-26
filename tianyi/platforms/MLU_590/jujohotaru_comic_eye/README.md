# JujoHotaru Comic 1 on MLU590

[Comic 1](https://huggingface.co/JujoHotaru/lora/tree/43dc6309b7d79357b80f72c37a38f7be6d557415)
is a Stable Diffusion 1.5 LoRA for manga-style eyes.

## Inference

The launcher downloads [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and the adapter on the first run. It uses LoRA weight 1.0, 50 PNDM steps,
guidance 7.5 and FP32 VAE decoding at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/jujohotaru_comic_eye/run.sh --prompt 'a comic portrait with expressive eyes' --seed 42 --output /outputs/comic.png
```

## Evaluation

Use `--full` for all 553 [GenEval](../../../../evaluation/geneval/README.md) prompts and seeds 42–594.
The score is the mean accuracy across six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model jujohotaru_comic_eye --full
```
