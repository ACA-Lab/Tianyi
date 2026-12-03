# TCD SDXL LoRA

The A100 run applied TCD SDXL LoRA to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/h1t/TCD-SDXL-LoRA/tree/81499fdd85015a3d54595bbdddb5fe29d449e103)

```sh
bash tianyi/models/tcd_sdxl_lora_h1t/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/tcd_sdxl_lora_h1t/bench.png
python3 evaluation/geneval/evaluate.py --model tcd_sdxl_lora_h1t
```

GenEval accepted 48/80 single-object images and 1/20 two-object images. The category mean was **0.325**. The archived run used the SDXL Euler scheduler and 50 steps. The reported score covers that configuration. [Evaluation](../../../evaluation/geneval)
