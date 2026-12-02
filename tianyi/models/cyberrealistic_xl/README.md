# CyberRealistic XL

Generate a single image on an A100.

```sh
bash tianyi/models/cyberrealistic_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cyberrealistic_xl/bench.png
```

The archived run generated 512 × 512 images in FP16 with 20 steps, guidance scale 7, a CUDA generator and the EulerDiscreteScheduler scheduler. The checkpoint loader uses the SDXL base configuration and text encoders. [Published model](https://huggingface.co/cyberdelia/CyberRealisticXL/tree/c04ae13b465d19763561a834d625a3d504a4f315) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model cyberrealistic_xl
```

The archived results give 79/80 correct single-object prompts and 15/20 correct two-object prompts. The mean of the two category accuracies is **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)
