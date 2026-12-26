# InfiniteYou on MLU590

[InfiniteYou](https://huggingface.co/ByteDance/InfiniteYou) uses a reference portrait to preserve the subject’s identity in a generated image. The AES Stage 2 pipeline loads FLUX.1-dev from ModelScope and the adapter and AntelopeV2 from Hugging Face. The [sampling configuration](../../../models/infiniteyou/config.json) uses BF16, 30 steps and guidance 3.5 at 864 × 1152.

## Inference

The control VAE and initial latents use consecutive draws from the same seed. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Only the sine and cosine tables are needed.

The five face analysis networks run on MLU590. FLUX moves components to the card as needed.

Example input · [reference.jpg](../../../models/infiniteyou/reference.jpg)

```bash
bash tianyi/platforms/MLU_590/infiniteyou/run.sh \
  --image /workspace/tianyi/models/infiniteyou/reference.jpg \
  --prompt 'A person wearing a blue jacket in a sunlit street.' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model infiniteyou
```

[GenEval](../../../../evaluation/geneval/README.md) uses the author’s example portrait for all 100 prompts and seeds 42–141. The CPU evaluator averages single-object and two-object accuracy. Both platforms passed 80 of 80 single-object prompts and 16 of 20 two-object prompts, scoring **0.90**.
