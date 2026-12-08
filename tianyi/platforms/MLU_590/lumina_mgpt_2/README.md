# Lumina-mGPT-2.0 on MLU590

Lumina-mGPT-2.0 is an autoregressive image generator. This entry runs the author's speculative Jacobi sampler in BF16 and splits 32 transformer layers evenly across two MLU590 cards. It shares the A100 checkpoint, MoVQGAN decoder and 768 × 768 sampling configuration, including CFG 4, temperature 1 and image top-k 4096. The inference entry downloads the [checkpoint](https://huggingface.co/Alpha-VLLM/Lumina-mGPT-2.0/tree/3d541ea5eceb13365be2412c8e363be2e2cc0bd7) and [decoder](https://huggingface.co/ai-forever/MoVQGAN/tree/68c4fb05a24ce9d49359ed10ec4cc571a18b03d3) on first use.

```sh
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/lumina_mgpt_2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval renders the same 100 prompts as A100 and scores the resulting images with the shared GenEval detector on MLU with matmul TF32 disabled, as in the precision run.

```sh
MLU_CARDS=0,1 python3 evaluation/geneval/evaluate_MLU590.py --model lumina_mgpt_2
```
