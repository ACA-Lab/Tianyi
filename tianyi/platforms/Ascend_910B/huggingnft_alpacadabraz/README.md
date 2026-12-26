# huggingnft/alpacadabraz on Ascend 910B

Generate a 128 × 128 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/alpacadabraz/tree/be55d707be261b551024b10aea29f0af658ab1d9).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_alpacadabraz/run.sh --seed 42 --output-dir /outputs/huggingnft_alpacadabraz
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 32 × 32.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_alpacadabraz
```

| Single device | FID | KID |
| --- | ---: | ---: |
| A100 | 158.92400080328525 | 0.18282401942990417 |
| Ascend 910B2C | 158.90014588237668 | 0.18277187301021147 |
