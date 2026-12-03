# DDPM Iris 256

Generate 256 × 256 RGB microscopy images on one A100 using the author’s unconditional DDPM with 1,000 steps. The runner fetches the original model checkpoint. [Model](https://huggingface.co/nakajimayoshi/ddpm-iris-256)

```sh
GPU_ID=0 bash tianyi/models/ddpm_iris_256/run.sh --seed 42 --output-dir /outputs/ddpm_iris_256
```

The archived IDR0160 run reports KID **0.19375891768973222** and FID **287.6009810256951**. [Evaluation](../../../evaluation/idr0160/README.md)
