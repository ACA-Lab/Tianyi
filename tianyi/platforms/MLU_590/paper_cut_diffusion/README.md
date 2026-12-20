# Stable Diffusion PaperCut on MLU590

[Stable Diffusion PaperCut](https://huggingface.co/Fictiverse/Stable_Diffusion_PaperCut_Model/tree/333275515ece0c1012d63b9c34586853f6a23d5a) creates illustrations that look like layers of cut paper. The launcher loads the Diffusers safetensors from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/paper_cut_diffusion/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/paper_cut_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/paper_cut_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.60625** on MLU590 and **0.60625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model paper_cut_diffusion
```
