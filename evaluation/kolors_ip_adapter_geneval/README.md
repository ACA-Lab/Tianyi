# Kolors IP-Adapter Plus on GenEval

Use `experiment/data/reference.png` from the archived run `M001050-kolors-ipplus-geneval100-20261108`. The evaluator verifies the reference hash and downloads the model weights through the inference launcher. GenEval prompts and the detector come from the shared evaluation image.

```bash
python -m evaluation.kolors_ip_adapter_geneval.evaluate --reference /path/to/reference.png
```

The run preserves the first 100 GenEval prompts and uses one reference across 80 single-object and 20 two-object prompts. The archived scores are **0.175** and **0.0**, with a two-category macro mean of **0.0875**. The score measures prompt adherence under that fixed image condition.

[GenEval](https://github.com/djghosh13/geneval) · [Kolors IP-Adapter Plus](https://github.com/Kwai-Kolors/Kolors/tree/master/ipadapter)
