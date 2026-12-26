# huggingnft/hapeprime on Ascend 910B

Generate a 256 × 256 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/hapeprime/tree/69cd7bb08beef1f509219010692481dc6e2cf4d4).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_hapeprime/run.sh --seed 42 --output-dir /outputs/huggingnft_hapeprime
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_hapeprime
```

| Single device | FID |
| --- | ---: |
| A100 | 396.5260630937477 |
| Ascend 910B2C | 396.45666474656406 |
