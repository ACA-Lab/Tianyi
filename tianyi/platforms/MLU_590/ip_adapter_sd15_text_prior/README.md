# SD1.5 IP-Adapter with Kandinsky prior (M000788)

The Kandinsky 2.2 prior passes its image embedding to IP-Adapter. Both stages run in FP16 on MLU590. The prior uses a CPU generator and IP-Adapter uses an MLU generator with the same seed.

```bash
bash tianyi/platforms/MLU_590/ip_adapter_sd15_text_prior/run.sh --prompt 'a photo of a bench' --output /outputs/ip-adapter.png
python3 evaluation/geneval/evaluate_MLU590.py --model ip_adapter_sd15_text_prior
```

The archived MLU590 GenEval100 score was **0.68750**. The evaluation uses the first 100 official prompts and seeds 42–141.
