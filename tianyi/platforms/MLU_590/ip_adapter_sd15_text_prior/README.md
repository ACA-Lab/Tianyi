# IP-Adapter SD1.5 with Kandinsky prior on MLU590

[IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729) conditions Stable Diffusion 1.5 on an image embedding. Here the Kandinsky 2.2 prior creates that embedding from the prompt, so no reference image is needed.

## Inference

The prior and adapter run in FP16 on MLU590. The prior draws noise on CPU and the adapter draws noise on MLU with the same seed. The example uses 50 DDIM steps and guidance 7.5 at 512 × 512.

```bash
bash tianyi/platforms/MLU_590/ip_adapter_sd15_text_prior/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/ip_adapter_sd15_text_prior/sample.png
```

## GenEval

The evaluator uses the first 100 prompts and seeds 42–141. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.68750** on MLU590 and **0.71250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ip_adapter_sd15_text_prior
```
