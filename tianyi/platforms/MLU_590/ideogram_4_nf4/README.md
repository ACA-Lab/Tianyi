# Ideogram 4 NF4 on MLU590

Ideogram 4 NF4 loads the conditional and unconditional transformers and the text encoder in NF4. The MLU port dequantizes each linear weight for BF16 computation and uses the original logit-normal schedule. The A100 and MLU runs used 512 × 512 pixels, 24 steps, guidance 7 and per-request seeds. The Hugging Face mirror carries the same checkpoint files under the publisher’s license. [Checkpoint mirror](https://huggingface.co/cocktailpeanut/ideogram-4-nf4/tree/4d1e30946e049807fd751d18ea5341e4c351ee75) · [Inference source](https://github.com/ideogram-oss/ideogram4/tree/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2)

```sh
bash tianyi/platforms/MLU_590/ideogram_4_nf4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ideogram_4_nf4/bench.png
```

The shared 100-prompt GenEval scored **0.21875** on both platforms. Inference runs on MLU590 and the images are scored on CPU. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ideogram_4_nf4
```
