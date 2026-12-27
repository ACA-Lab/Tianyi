# Comic Diffusion on Ascend 910B

The runner downloads the [Hugging Face checkpoint](https://huggingface.co/ogkalu/Comic-Diffusion). It generates a 512 × 512 image with the [A100 settings](../../../models/comic_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/comic_diffusion/run.sh --prompt 'A brass telescope on a balcony' --seed 42 --output /outputs/comic_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model comic_diffusion
```
