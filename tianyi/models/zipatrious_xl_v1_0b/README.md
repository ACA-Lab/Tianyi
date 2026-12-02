# Zipatrious XL v1.0b

Generate an image on one A100.

```sh
bash tianyi/models/zipatrious_xl_v1_0b/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/zipatrious_xl_v1_0b/bench.png
```

The archived run used `Zipatrious_XL_v1.0b.safetensors` from the SDXL Photoreal Merged Models collection. Its single-file checkpoint supplies the UNet, VAE and both text encoders. The run loaded them in FP16 and generated 512 × 512 images with 50 Euler steps, guidance 7.5 and a CPU random generator. [Checkpoint](https://huggingface.co/deadman44/SDXL_Photoreal_Merged_Models/blob/908b950d7f8e061c86aecf6adf8f0a59cc8ad829/Zipatrious_XL_v1.0b.safetensors) · [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model zipatrious_xl_v1_0b
```

The archived detector marked 80/80 single-object and 12/20 two-object images correct. The mean category accuracy is **0.8**. [GenEval protocol](../../../evaluation/geneval/README.md)
