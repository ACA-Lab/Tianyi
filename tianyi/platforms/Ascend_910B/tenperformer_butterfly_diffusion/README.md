# tenperformer/butterfly_gen_model_diffusion on Ascend 910B

Sample with the [Hugging Face checkpoint](https://huggingface.co/tenperformer/butterfly_gen_model_diffusion) in 1,000 steps, up to 4 images per batch.

```bash
bash tianyi/platforms/Ascend_910B/tenperformer_butterfly_diffusion/run.sh --seed 42 --output-dir /outputs/tenperformer_butterfly_diffusion
```

Evaluate seeds 42–141 against the 70 [Imageomics test images](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill) with Clean-FID on CPU.

```bash
python3 -m evaluation.butterfly.evaluate_ascend910b --model tenperformer_butterfly_diffusion
```
