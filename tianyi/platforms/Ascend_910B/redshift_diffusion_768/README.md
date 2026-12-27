# Redshift Diffusion 768 on Ascend 910B

The runner downloads the [Hugging Face checkpoint](https://huggingface.co/nitrosocke/redshift-diffusion-768) and generates a 512 × 512 image with the [A100 settings](../../../models/redshift_diffusion_768/config.json).

```bash
bash tianyi/platforms/Ascend_910B/redshift_diffusion_768/run.sh --prompt 'Redshift style, a brass telescope on a balcony' --seed 42 --output /outputs/redshift_diffusion_768.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model redshift_diffusion_768
```
