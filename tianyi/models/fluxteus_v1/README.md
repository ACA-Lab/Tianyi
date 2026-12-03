# Fluxteus v1

Generate images on one A100 using the transformer, text encoders and VAE from the single Fluxteus checkpoint. The ComfyUI graph casts the transformer and both text encoders to BF16 and frees the sampling models before decoding. It uses 1024 × 1024 pixels, 50 Euler steps, the simple schedule, CFG 1 and FLUX guidance 3.5. [Checkpoint](https://huggingface.co/dataautogpt3/FluxteusV1/tree/691a55627d8e0172572e1959006bd54bb0bb75a3) · [Workflow](workflow.json)

```sh
bash tianyi/models/fluxteus_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fluxteus_v1/bench.png
```

GenEval accepted 76/80 single-object and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.825**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model fluxteus_v1
```
