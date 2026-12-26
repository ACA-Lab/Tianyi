# huggingnft/azuki on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/azuki/tree/12cbc9a910eb7e68a2cc441014b18d8687c6c213).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_azuki/run.sh --seed 42 --output-dir /outputs/huggingnft_azuki
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 32 × 32.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_azuki
```

| Single device | FID | KID |
| --- | ---: | ---: |
| A100 | 231.2242702448691 | 0.2560127638869581 |
| Ascend 910B2C | 231.18255067605614 | 0.2559385457153595 |
