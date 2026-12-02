# HARDblend

Generate a single image on an A100.

```sh
bash tianyi/models/hardblend/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hardblend/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/theintuitiveye/HARDblend/tree/b06393eb67975446cfb26395fd1c4c6ee9b68ca4) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model hardblend
```

The archived results give 79/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)
