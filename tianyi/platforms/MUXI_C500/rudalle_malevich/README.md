# ruDALL-E Malevich

Malevich generates 512 × 512 images from text by sampling image tokens and decoding them with a wavelet VQGAN. C500 and A100 use the same FP16 transformer, FP32 decoder, top-k 2048, top-p 0.99, and temperature 1. [Model weights](https://huggingface.co/ai-forever/rudalle-Malevich/tree/87ef2bc10f02da71b61003aeed15cc6bbc0557cf) · [Tokenizer and VQGAN](https://huggingface.co/sberbank-ai/rudalle-utils/tree/90537eeda1e5f237a9e4d845dd44bbc3747efe0c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the three files from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/rudalle_malevich/run.sh \
  --prompt 'рыжая лиса в заснеженном лесу' --seed 42 --output /outputs/fox.png
```

The separate GenEval evaluator generates one image per prompt for the first 100 prompts and scores the saved images. Both platforms scored 0.025 in the archived runs. [Dataset and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rudalle_malevich
```
