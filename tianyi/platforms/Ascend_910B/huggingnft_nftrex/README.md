# huggingnft/nftrex on Ascend 910B

Generate a 1024 × 1024 image with the [Lightweight GAN checkpoint](https://huggingface.co/huggingnft/nftrex/tree/9100d0f5f3c0f29f5b516e521394ac52598b080a).

```sh
bash tianyi/platforms/Ascend_910B/huggingnft_nftrex/run.sh --seed 42 --output-dir /outputs/huggingnft_nftrex
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares 10,000 samples with 49,859 [CC0 Nouns images](https://huggingface.co/datasets/m1guelpf/nouns/tree/505bb434cc751d0b5158ae82f368a7c63e7a94c6) at 256 × 256.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_nftrex
```

| Single device | FID |
| --- | ---: |
| A100 | 198.84497831034014 |
| Ascend 910B2C | 198.8222652634726 |
