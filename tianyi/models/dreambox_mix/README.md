# Dreambox Mix

Generate one image on an A100.

```sh
bash tianyi/models/dreambox_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreambox_mix/bench.png
```

The archived run used the CLIP, VAE and UNet weights from `dreamboxMix-O-fp16.ckpt` in FP16. The external CLIP files supply the encoder configuration and tokenizer. It generated 512 × 512 images using 20 PNDM steps, guidance 7.5 and a seeded CUDA generator. [Model checkpoint](https://huggingface.co/rim0/dreambox-mix/tree/078e5ce98f6267c895e37673d31579bec7721a8f) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model dreambox_mix
```

The archived run scored 75/80 for single objects and 4/20 for two objects. The mean category accuracy is **0.56875**. [GenEval protocol](../../../evaluation/geneval/README.md)
