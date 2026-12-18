# NextStep-1-Large on MLU590

[NextStep-1-Large](https://huggingface.co/stepfun-ai/NextStep-1-Large) builds an image one token at a time. The [A100 settings](../../../models/nextstep_1_large/config.json) produce a 512 × 512 image from 1,024 tokens, with 28 flow steps per token and CFG 7.5. The model and VAE run in BF16 on one MLU590.

## Inference

Build the [shared image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The first run downloads the checkpoint from Hugging Face. The sampler reconstructs the A100 random inputs from the seed and the shared tables in `$HF_HOME/tianyi/a100-sincos`. For an empty cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share that directory with the MLU host.

```sh
bash tianyi/platforms/MLU_590/nextstep_1_large/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nextstep_1_large
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU detector accepted 78 of 80 single-object images and 16 of 20 two-object images. Averaging the two rates gives 0.8875 on MLU590 and 0.86875 on A100.
