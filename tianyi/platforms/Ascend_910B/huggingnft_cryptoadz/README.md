# huggingnft/cryptoadz-by-gremplin on Ascend 910B

Generate a 128 × 128 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/cryptoadz-by-gremplin/tree/4961183b1e0e1ba58f81233556a1c89b35c3cdb7).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_cryptoadz/run.sh --seed 42 --output-dir /outputs/huggingnft_cryptoadz
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_cryptoadz
```

| Single device | FID |
| --- | ---: |
| A100 | 255.67729134912273 |
| Ascend 910B2C | 255.603067441821 |
