# Anything-Preservation

Generate an anime-style illustration on one NVIDIA A100. The runner downloads the original Diffusers text encoder, UNet and VAE in PyTorch `.bin` format from AdamOswald1's pinned release. Inference uses FP16, 512 × 640 images, 50 DPM-Solver multistep iterations and guidance scale 12. The fixed negative prompt is in the model configuration. [Model release](https://huggingface.co/AdamOswald1/Anything-Preservation/tree/cfdfefe3a6f357c1a47b5e9c49d551ea1fc49596) · [Generation settings](config.json)

```bash
bash tianyi/models/anything_preservation/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_preservation/bench.png
```

Run all 100 prompts in the archived GenEval protocol. The official evaluator marked 72 of 80 single-object prompts and 7 of 20 two-object prompts correct. The mean of the two category accuracies was **0.625**. [GenEval dataset and evaluation procedure](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model anything_preservation
```
