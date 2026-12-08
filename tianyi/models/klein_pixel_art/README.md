# Pixel Art LoRA for FLUX.2 Klein 4B

Merge the publisher’s 86 ComfyUI LoRA updates into the Klein transformer at strength 1, multiplying and summing in FP32 before storing each FP16 weight. The archived run used one A100, FP32 VAE decoding, 512 × 512 pixels, 50 steps and a CPU generator. The launcher passes the archived guidance value of 7.5, and the distilled checkpoint uses its built-in guidance. [Published weights](https://huggingface.co/Limbicnation/pixel-art-lora/tree/0ac8e5c3400af68228811edc324721e25fc26777) · [Sampling settings](config.json)

```sh
bash tianyi/models/klein_pixel_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/klein_pixel_art/bench.png
```

GenEval accepted 80/80 single-object and 15/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model klein_pixel_art
```
