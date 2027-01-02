# HDM XUT 340M Anime on MLU590

[HDM XUT](https://huggingface.co/KBlueLeaf/HDM-xut-340M-anime)
generates anime images from text. The denoiser and Qwen3 text encoder run
in FP16, and the VAE decodes in FP32. The CPU handles antialiased resizing
of the position map.

## Inference

The launcher downloads the [pinned checkpoint](../../../models/hdm_xut_340m_anime/config.json)
and generates a 512 × 512 image in 50 steps with guidance 7.5 and an empty
negative prompt.

```sh
bash tianyi/platforms/MLU_590/hdm_xut_340m_anime/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval](../../../../evaluation/geneval/README.md) prompts
in order in one process. Each prompt has its own noise seed (42–141).
TREAD uses a separate random stream for token selection that starts with
the first seed and continues across prompts.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hdm_xut_340m_anime
```

The A100 and MLU590 retests both scored 0.00625. Each passed one of 80
single-object prompts and none of the 20 two-object prompts. The passing
prompt was 00068 on A100 and 00035 on MLU590.
