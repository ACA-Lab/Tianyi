# Bad Artist on MLU590

[Bad Artist](https://huggingface.co/nick-x-hacker/bad-artist/tree/e0186f4303e6d2576cf6dc5eeb18a7cc86a159d5) is a textual inversion embedding for negative prompts. The launcher downloads the embedding and [Valorant Diffusion](https://huggingface.co/ItsJayQz/Valorant_Diffusion) from Hugging Face.

## Inference

Run from the repository root. Use `bad-artist` in the negative prompt to activate the embedding. Inference uses FP16 and CLIP skip 2.

```bash
bash tianyi/platforms/MLU_590/bad_artist/run.sh \
    --prompt 'a castle on a hill' --negative-prompt 'sketch by bad-artist' --seed 42 --output /outputs/bad_artist/sample.png
```

## GenEval

The [settings](../../../models/bad_artist/config.json) match the A100 benchmark at 512 × 512 with 50 PNDM steps, guidance 7.5 and seeds 42–141. GenEval leaves the negative prompt empty, so the embedding stays inactive during evaluation.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.59375** on MLU590 and **0.59375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model bad_artist
```
