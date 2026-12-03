# SDXL Little Tinies

Apply `Little_Tinies.safetensors` to SDXL 1.0 at weight 1. The archived run used one A100, an FP16 pipeline, a CUDA generator and the base Euler scheduler. It generated 768 × 768 images in 20 steps with guidance 5. [Adapter](https://huggingface.co/alvdansen/littletinies/tree/b2de82a8d0310c383342d939ab4f811c6f65adc0) · [Configuration](config.json)

```sh
bash tianyi/models/sdxl_little_tinies/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_little_tinies/bench.png
```

GenEval accepted 77/80 single-object images and 13/20 two-object images across 100 prompts. Mean category accuracy was **0.80625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_little_tinies
```
