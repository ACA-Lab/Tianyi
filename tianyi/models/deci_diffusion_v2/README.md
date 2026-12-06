# DeciDiffusion v2.0

The A100 run generates 512 × 512 images in FP16 with the released FlexibleUNet weights, 30 DDIM steps, guidance scale 7.0 and guidance rescale 0.8. Inference downloads the pinned model release from Hugging Face. [Model release and license](https://huggingface.co/Deci/DeciDiffusion-v2-0/tree/82c0da63edee713406247ce4dcdc847ac618fbd5) · [Generation settings](config.json)

```bash
bash tianyi/models/deci_diffusion_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/deci_diffusion_v2/bench.png
```

Run the 100-prompt GenEval evaluation from the repository root. The A100 run scored **0.4625**, with 58 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model deci_diffusion_v2
```
