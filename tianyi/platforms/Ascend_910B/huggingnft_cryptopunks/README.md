# huggingnft/cryptopunks on Ascend 910B

Generate a 128 × 128 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/cryptopunks/tree/009f3dd9148d7878c259a1a76a8568250551a962).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_cryptopunks/run.sh --seed 42 --output-dir /outputs/huggingnft_cryptopunks
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_cryptopunks
```

| Single device | FID |
| --- | ---: |
| A100 | 195.034512162535 |
| Ascend 910B2C | 194.73262773574518 |
