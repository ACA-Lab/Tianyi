# Latent 32 GA-8 on Ascend 910B

The runner downloads the [latent DDPM](https://huggingface.co/Likalto4/latent_32_ga-8) and [SD 1.4 VAE](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4). Each seed produces one 512 × 512 grayscale preview after 1,000 steps.

```sh
bash tianyi/platforms/Ascend_910B/latent_32_ga8/run.sh --seed 42 --output-dir /outputs/synthetic
python3 -m evaluation.clean_fid.evaluate_ascend910b --model latent_32_ga8
```

Clean-FID and KID compare seeds 42–141 with 100 images from [IMDB 2.0](https://ibdc.dbt.gov.in/ibia/study_details_print/MAMOS_1000000050/). The evaluator streams the official archive and converts one DICOM per patient. See the [dataset terms](https://github.com/krithikarangarajan-coe/imdb_ibia/blob/8c994deaf526ee9109d93850824166dee6a86286/DATASET_LICENSE.md).
