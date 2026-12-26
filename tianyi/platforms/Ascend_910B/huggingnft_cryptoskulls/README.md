# huggingnft/cryptoskulls on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/cryptoskulls/tree/24eb420cbc0e8a87956aefbcd3ab43c32fc56fad).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_cryptoskulls/run.sh --seed 42 --output-dir /outputs/huggingnft_cryptoskulls
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_cryptoskulls
```

| Single device | FID |
| --- | ---: |
| A100 | 174.86667518712403 |
| Ascend 910B2C | 174.79995138337176 |
