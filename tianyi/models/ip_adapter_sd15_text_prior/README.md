# IP-Adapter SD1.5 with Kandinsky Text Prior

The archived run passed each prompt to the Kandinsky 2.2 prior. Its 1280-dimensional image embedding conditioned the SD1.5 ViT-G IP-Adapter. The adapter kept its own default positive and negative text prompts. The prior used a seeded CPU generator and the adapter used the same seed on CUDA for 50 DDIM steps at 512 × 512. The SD1.5 pipeline decoded with Stability AI's FT-MSE VAE in FP32. [Model release](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729) · [IP-Adapter implementation](https://github.com/tencent-ailab/IP-Adapter/tree/62e4af9d0c1ac7d5f8dd386a0ccf2211346af1a2) · [Generation settings](config.json)

```bash
bash tianyi/models/ip_adapter_sd15_text_prior/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ip_adapter_sd15_text_prior/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7125**, with 78 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model ip_adapter_sd15_text_prior
```
