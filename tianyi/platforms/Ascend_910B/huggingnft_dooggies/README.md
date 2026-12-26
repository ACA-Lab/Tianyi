# huggingnft/dooggies on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/dooggies/tree/47e0f2f29e6839f79ba6858c581e01d0d4460f9d).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_dooggies/run.sh --seed 42 --output-dir /outputs/huggingnft_dooggies
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_dooggies
```

| Single device | FID |
| --- | ---: |
| A100 | 248.4357076841672 |
| Ascend 910B2C | 248.39227234433184 |
