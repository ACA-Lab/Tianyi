# huggingnft/boredapeyachtclub on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/boredapeyachtclub/tree/0155d130b2951e3ed4889e4773d804a5979a8734).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_boredapeyachtclub/run.sh --seed 42 --output-dir /outputs/huggingnft_boredapeyachtclub
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_boredapeyachtclub
```

| Single device | FID | KID |
| --- | ---: | ---: |
| A100 | 375.04874621130676 | 0.5060183855547233 |
| Ascend 910B2C | 374.96319175667026 | 0.5059006290528983 |
