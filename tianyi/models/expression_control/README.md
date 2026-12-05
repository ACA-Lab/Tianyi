# ExpressionControl

```sh
tianyi/models/expression_control/run.sh --prompt "a close-up portrait of a smiling woman" --output /outputs/portrait.png
python3 -m evaluation.geneval.evaluate --model expression_control
```

The A100 run applied the happy LoRA at weight 1.0 to BF16 FLUX.2 Klein 9B with model CPU offload. It generated 768 × 768 images with four steps and guidance 1.0. The base checkpoint requires Hugging Face access. [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216) · [Adapter](https://huggingface.co/NO8D/ExpressionControl/tree/84eaa1837b0cc47315bb2e887c6fb93b29753854)

Run `M001362-t2i-02` passed all 80 single-object and all 20 two-object prompts in the GenEval prefix, for a score of **1.0**. GenEval scores object adherence. [GenEval protocol](../../../evaluation/geneval/README.md)
