# CryptoAdz Lightweight GAN

```sh
tianyi/models/huggingnft_cryptoadz/run.sh --output-dir /outputs/huggingnft_cryptoadz
python -m evaluation.nouns.evaluate --model huggingnft_cryptoadz
```

The generator produces 128 × 128 RGB avatars in batches of 32. The evaluation
uses 10,000 generated avatars and 49,859 Nouns references on the 256 × 256
feature canvas.
[Checkpoint](https://huggingface.co/huggingnft/cryptoadz-by-gremplin/tree/4961183b1e0e1ba58f81233556a1c89b35c3cdb7)
[Nouns evaluation](../../../evaluation/nouns/)
