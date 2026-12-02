# CompVis LDM Text-to-Image Large 256

The archived A100 benchmark used CompVis's released LDM BERT encoder, conditional UNet, KL autoencoder and DDIM scheduler. It generated 256 × 256 images with FP16 weights, 50 steps, guidance scale 6 and a CUDA generator. [Model release](https://huggingface.co/CompVis/ldm-text2im-large-256/tree/30de525ca11a880baea4962827fb6cb0bb268955) · [Generation settings](config.json)

```bash
bash tianyi/models/ldm_text2im_large_256/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ldm_text2im_large_256/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.5625**, with 74 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model ldm_text2im_large_256
```
