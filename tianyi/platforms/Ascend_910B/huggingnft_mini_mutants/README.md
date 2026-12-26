# huggingnft/mini-mutants on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/mini-mutants/tree/10e5e05cc8317b67f31080ecf6775c58b751d872).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_mini_mutants/run.sh --seed 42 --output-dir /outputs/huggingnft_mini_mutants
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_mini_mutants
```

| Single device | FID |
| --- | ---: |
| A100 | 141.75258108835712 |
| Ascend 910B2C | 141.71409328848569 |
