# Norweigen Fjords on MLU590

Norweigen Fjords is a Stable Diffusion text-to-image checkpoint for fjord landscapes. The launcher downloads the [pinned Diffusers model](https://huggingface.co/StatsGary/norweigen-fjords-fjords/tree/c96149737874fafe32214788a63284c094c05048). The benchmark used FP16, 512 × 512 images, 50 requested PNDM steps, guidance 7.5 and seeded CPU noise. The MLU implementation preserves the repaired FP16 GroupNorm path in the UNet and VAE.

```sh
tianyi/platforms/MLU_590/norweigen_fjords/run.sh --prompt 'a fjord at sunrise' --seed 42 --output /outputs/fjord.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model norweigen_fjords
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.60625 on A100 and 0.63125 on MLU590.
