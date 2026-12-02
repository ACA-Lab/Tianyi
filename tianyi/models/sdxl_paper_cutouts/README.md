# SDXL PaperCutouts DreamBooth

Generate an image on one A100.

```sh
bash tianyi/models/sdxl_paper_cutouts/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/sdxl_paper_cutouts/bench.png
```

The evaluation applied the PaperCutouts LoRA to SDXL 1.0 at scale 1.0. It used the base scheduler, FP16, eight steps and guidance 5 at 512 × 512. [PaperCutouts checkpoint](https://huggingface.co/Norod78/sdxl-PaperCutouts-Dreambooth/tree/4f79a0272997fe88d615b2a59ca1735a2c1f5019) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_paper_cutouts
```

The archived detector marked 26/80 single-object and 2/20 two-object images correct. The mean category accuracy is **0.2125**. [GenEval protocol](../../../evaluation/geneval/README.md)
