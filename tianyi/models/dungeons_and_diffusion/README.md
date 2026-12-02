# Dungeons-and-Diffusion

Dungeons-and-Diffusion generates fantasy character illustrations from text. The A100 benchmark used the Diffusers pipeline in the author's repository, with its PNDM scheduler, float16 weights, 512 × 512 images, 20 denoising steps and guidance scale 7.5. [Model card](https://huggingface.co/0xJustin/Dungeons-and-Diffusion/blob/5f3dc2e54780002eba1ffe77a8868b31a506e4b3/README.md) · [Benchmark configuration](config.json)

From the repository root, generate a single image. The launcher builds the A100 inference image on first use and caches the pinned model components from Hugging Face.

```bash
bash tianyi/models/dungeons_and_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/dungeons_and_diffusion/bench.png
```

The archived GenEval run scored **0.59375** on 100 images. Run the complete evaluation from the repository root.

```bash
python3 evaluation/geneval/evaluate.py --model dungeons_and_diffusion
```

The command generates one image per benchmark prompt and runs the official GenEval scorer. Add `--smoke` to check the first image only. [Evaluation script](../../../evaluation/geneval/evaluate.py)
