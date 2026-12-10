# Krea 2 Turbo Style Reference

Example input · [flux-clay.jpg](flux-clay.jpg)

```sh
tianyi/models/krea2_style_reference/run.sh --image /workspace/tianyi/models/krea2_style_reference/flux-clay.jpg --prompt "a white yeti reading a book" --output /outputs/yeti.png
python3 -m evaluation.krea2_style.evaluate
```

The A100 run used the author's pipeline with BF16, model CPU offload, eight steps and 512 × 512 output. The base weights require Krea's Hugging Face access approval. [Base](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7) · [Adapter](https://huggingface.co/ostris/krea2_turbo_style_reference/tree/269e1e4266b89bbabdc64a4f8cebfa0b7254078a)

Run `M001486-krea2-style-geneval100-20261111` scored **0.3875** on the first 100 GenEval prompts with a fixed reference. The author's public PNG decodes to the same RGB pixels as the archived reference. GenEval measures object-prompt adherence under style conditioning. [Public reference](https://huggingface.co/ostris/Krea2OstrisEdit/blob/f7c8fb245171282be356f9fb00e9710dc1830042/images/style_ref_clean.png) · [GenEval protocol](../../../evaluation/geneval/README.md)
