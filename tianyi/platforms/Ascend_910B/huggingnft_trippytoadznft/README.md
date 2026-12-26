# huggingnft/trippytoadznft on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/trippytoadznft/tree/41a967dbf0c0f9e00495b728b1159e3dbb4498dd).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_trippytoadznft/run.sh --seed 42 --output-dir /outputs/huggingnft_trippytoadznft
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_trippytoadznft
```

| Single device | FID |
| --- | ---: |
| A100 | 323.334523062273 |
| Ascend 910B2C | 323.2903562055661 |
