# FLUX President K DJ LoRA on MLU590

This adapter generates portraits of Kim Dae-jung with FLUX.1-dev. Include `president_K_DJ` in the prompt.
It runs in BF16 at 1024 × 1024 with 28 FlowMatch Euler steps and guidance 3.5.
[Model card](https://huggingface.co/openfree/president-k-dj/tree/b36681f9579a91b539e9e7b4ab30bd48147d2181)

```bash
bash tianyi/platforms/MLU_590/openfree_flux_president_k_dj/run.sh \
    --prompt 'A person at a cafe president_K_DJ' --seed 42 --output /outputs/sample.png
```

GenEval uses the first 100 prompts with the model trigger and CPU seeds 42–141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_president_k_dj
```
