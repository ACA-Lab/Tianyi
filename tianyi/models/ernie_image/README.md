# ERNIE Image

The archived run used two A100s with balanced BF16 placement and a 35 GiB limit per GPU. The VAE decodes in FP32. It generated 1024 × 1024 images with 50 steps and guidance scale 4. The native prompt enhancer ran for every prompt, with its random seed synchronized to the latent generator. [Model release](https://huggingface.co/baidu/ERNIE-Image/tree/5346b31d68c9c23758ba56ef8be5e9dc174c7f99) · [Generation settings](config.json)

```bash
bash tianyi/models/ernie_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie_image/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.975**, with 80 of 80 single-object prompts and 19 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model ernie_image
```
