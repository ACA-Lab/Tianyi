# Paper Cut Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/paper_cut_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/paper_cut_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Fictiverse/Stable_Diffusion_PaperCut_Model/tree/333275515ece0c1012d63b9c34586853f6a23d5a) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model paper_cut_diffusion
```

The archived results give 77/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.60625**. [GenEval protocol](../../../evaluation/geneval/README.md)
