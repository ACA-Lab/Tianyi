# HentaiDiffusion on MLU590

[HentaiDiffusion](https://huggingface.co/yulet1de/hentaidiffusion/tree/56a30417f28a14bf37c9aa251dc4ff77f08c5431)
is a Stable Diffusion checkpoint for anime illustrations.
The example uses the bundled VAE to render a landscape.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/yulet1de_hentaidiffusion/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/yulet1de_hentaidiffusion/run.sh \
    --prompt 'a harbor at sunset, blue fishing boats, anime background' \
    --seed 42 --output /outputs/harbor.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model yulet1de_hentaidiffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
