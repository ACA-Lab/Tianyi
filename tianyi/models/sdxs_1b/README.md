# AiArtLab SDXS-1B

Generate a 1024 × 1408 image on one A100 using AiArtLab's custom SDXS pipeline. The benchmark used its Qwen 3.5 text encoder, UNet and asymmetric VAE in FP16, with 40 FlowMatch Euler steps, guidance scale 5 and the negative prompt in the configuration. The launcher downloads the pinned model and its Python pipeline, and runs them in the SDXS environment in the A100 image. [Model release](https://huggingface.co/AiArtLab/sdxs-1b/tree/8620c1fa44f0e539be67edecbe7802edf84a1105) · [Generation settings](config.json)

AiArtLab licenses the model and its pipeline for noncommercial use. Commercial use requires written authorization from AiArtLab. [Model license](https://huggingface.co/AiArtLab/sdxs-1b/blob/8620c1fa44f0e539be67edecbe7802edf84a1105/LICENSE)

```bash
bash tianyi/models/sdxs_1b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxs_1b/bench.png
```

Run the archived GenEval protocol from the repository root. The official evaluator marked 55 of 80 single-object prompts and 8 of 20 two-object prompts correct, giving a score of **0.54375** across the two categories. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sdxs_1b
```
