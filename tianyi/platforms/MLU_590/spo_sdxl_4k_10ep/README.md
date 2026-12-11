# SPO SDXL 4k-p 10ep on MLU590

SPO SDXL is an SDXL checkpoint fine-tuned with step-by-step preference optimization. The launcher downloads the [pinned merged checkpoint](https://huggingface.co/SPO-Diffusion-Models/SPO-SDXL_4k-p_10ep/tree/2fc574eb877915738abc65e4a45ce58999262a4f). Both GenEval runs used the bundled FP16 VAE, a 512 × 512 canvas, 50 Euler steps, guidance 7.5 and seeded CPU noise. The MLU adaptation preserves FP16 rounding in the projections, GroupNorm and VAE attention.

```sh
tianyi/platforms/MLU_590/spo_sdxl_4k_10ep/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model spo_sdxl_4k_10ep
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.46250 on A100 and 0.44375 on MLU590.
