# huggingnft/cyberkongz on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/cyberkongz/tree/87809a0e65e69a2d567f4a2041ad10b1278b09f6).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_cyberkongz/run.sh --seed 42 --output-dir /outputs/huggingnft_cyberkongz
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_cyberkongz
```

| Single device | FID |
| --- | ---: |
| A100 | 253.3548767992449 |
| Ascend 910B2C | 253.33265351025534 |
