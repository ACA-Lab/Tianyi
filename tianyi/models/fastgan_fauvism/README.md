# HugGAN FastGAN Few-Shot Fauvist Still Life

Generate 1024 × 1024 Fauvist still lifes on one A100 using the original HugGAN
generator. [Model](https://huggingface.co/huggan/fastgan-few-shot-fauvism-still-life/tree/502ee8340517914274b3defaf5dfe3a29240c71f)

```sh
bash tianyi/models/fastgan_fauvism/run.sh --seed 42 --output-dir /outputs/fauvism
```

[Eleven-reference KID evaluation](../../../evaluation/fauvism_kid/)
