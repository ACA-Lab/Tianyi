# Latent 32 GA-8

This unconditional model runs the native 1,000-step DDPM in latent space, decodes with the archived SD 1.4 VAE and min-max scales the first decoded channel to a 512 × 512 grayscale preview. [Model](https://huggingface.co/Likalto4/latent_32_ga-8/tree/564aed87c08832961cbcbaf2fb26e26ed3495753) · [Weights](config.json)

```bash
bash tianyi/models/latent_32_ga8/run.sh --seed 42 --output-dir /outputs/synthetic
python3 evaluation/clean_fid/evaluate.py --model latent_32_ga8
```

The evaluation compares 100 synthetic previews with 100 reference images from one study per patient in the fixed IMDB 2.0 subset. It streams the official archive and uses the dataset authors' DICOM windowing and 512-pixel letterbox conversion. The archived Clean-FID was **256.784426** and KID was **0.299191**. These are small-sample distribution scores. [IBIA study and contributors](https://ibdc.dbt.gov.in/ibia/study_details_print/MAMOS_1000000050/) · [Dataset terms](https://github.com/krithikarangarajan-coe/imdb_ibia/blob/8c994deaf526ee9109d93850824166dee6a86286/DATASET_LICENSE.md)
