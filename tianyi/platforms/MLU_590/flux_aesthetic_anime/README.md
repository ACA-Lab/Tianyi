# FLUX Aesthetic Anime on MLU590

This LoRA gives FLUX.1-dev images an anime illustration style. It runs at
strength 1.0 and takes a plain prompt without a trigger word.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/dataautogpt3/FLUX-AestheticAnime/tree/ba98f43cf0059dc67ce2b1a7e718458bd74b9513)
from Hugging Face. Inference uses BF16 at 512 × 512 with 20 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/flux_aesthetic_anime/run.sh \
    --prompt 'a hilltop town under pink evening clouds' --seed 42 --output /outputs/flux_aesthetic_anime.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_aesthetic_anime
```
