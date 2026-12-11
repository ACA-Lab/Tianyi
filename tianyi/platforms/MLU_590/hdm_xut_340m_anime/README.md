# HDM XUT 340M Anime on MLU590

HDM XUT is an anime text-to-image model with a Qwen3 text encoder. The launcher fetches the pinned checkpoint and uses the A100 GenEval preset of 512 × 512, 50 steps and guidance 7.5. MLU590 runs the denoiser and sends the positional map to CPU for bilinear antialiasing. [Checkpoint](https://huggingface.co/KBlueLeaf/HDM-xut-340M-anime/tree/7c9e455a9722811bd9eec7eb38b4c8712a7ef290)

## Inference

```sh
tianyi/platforms/MLU_590/hdm_xut_340m_anime/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hdm_xut_340m_anime
```

The 100-prompt GenEval run scored 0.01250 on A100 and MLU590.
