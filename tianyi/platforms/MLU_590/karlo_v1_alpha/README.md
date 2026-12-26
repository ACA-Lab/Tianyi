# Karlo v1 Alpha on MLU590

[Karlo v1 Alpha](https://huggingface.co/kakaobrain/karlo-v1-alpha/tree/5ee45298e0956749e621bcb30c799a0b599afa83) is a text-to-image model with a prior, a decoder and a super-resolution stage. The launcher downloads the pinned checkpoint. The archived FP16 run used 25 prior steps, 50 decoder steps and 7 super-resolution steps on a 512 × 512 canvas, with a seeded CPU generator.

```sh
tianyi/platforms/MLU_590/karlo_v1_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model karlo_v1_alpha
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. Both archived runs scored 0.66875.
