# Chroma1 HD on MLU590

[Chroma1 HD](https://huggingface.co/lodestones/Chroma1-HD/tree/0e0c60ece1e82b17cb7f77342d765ba5024c40c0) generates images from text. The launcher downloads the pinned Diffusers checkpoint from Hugging Face and loads the T5 text encoder, transformer and VAE in FP16 on one MLU590.

## Inference

The [sampling settings](../../../models/chroma1_hd/config.json) use 50 FlowMatch Euler steps, shift 3 and guidance 7.5. The example writes a 512 × 512 image to `outputs/chroma1_hd/bench.png`.

```bash
bash tianyi/platforms/MLU_590/chroma1_hd/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/chroma1_hd/bench.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 51 of 80 single-object images and 7 of 20 two-object images passed. The mean category accuracy was **0.49375** on MLU590 and **0.48125** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model chroma1_hd
```
