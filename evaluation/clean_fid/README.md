# Clean-FID distribution tests

[Dataset selection and metric rationale](../README.md#distribution-comparisons-with-clean-fid)

You can generate the frozen outputs and score them in separate invocations.

```sh
python3 evaluation/clean_fid/evaluate.py --model ddpm_cifar10_demo --generate-only
python3 evaluation/clean_fid/evaluate.py --model ddpm_cifar10_demo --score-only
```

Generate the model's recorded number of images using consecutive seeds starting at 42. Each model config selects the historical metric, reference set, device and scoring batch size. The first run downloads the model, evaluator weights and required reference data. Results are written to `outputs/<model>/<benchmark>/metrics.json`. [Clean-FID](https://github.com/GaParmar/clean-fid)

```bash
python3 evaluation/clean_fid/evaluate.py --model ddpm_cifar10_demo
```

For the following C500 evaluations, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```bash
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model cfm_cifar10_32
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpm_anime_faces_64
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpm_cifar10_demo
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpm_colage
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpo_aesthetic_celebahq
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model diffusion_aurora_256
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model facegen_v1
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model fastgan_anime_face
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model fastgan_painting
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_bedroom
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_cat
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_celebahq
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_church
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_cifar10
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_bedroom
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_cat
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_celebahq
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_church
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model huggan_stylegan_cat
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model latent_32_ga8
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model pixel_art_jrpg_background
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model r3gan_imagenet32
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model r3gan_imagenet64
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model sd_class_pokemon_32
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model sd_class_pokemon_64
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model shoe_generator
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model vec2face
```

| Reference | Frozen evaluation inputs | Reported metrics |
| --- | --- | --- |
| CIFAR-10 | The first 100 records per class from the official Python test batch. The decoder keeps the original 32 × 32 RGB pixels. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | FID and polynomial KID versus 1,000 real images |
| ImageNet golden retriever | All 50 class-207 validation JPEGs from the 32 × 32 or 64 × 64 ImageNet-1k repack used by the model. [32 × 32 validation source](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-32x32) · [64 × 64 validation source](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64) | FID and polynomial KID against 50 real images |
| Footwear | The first 300 distinct single-image records in the seed-42 permutation of the XuVV test shard. Convert the originals to RGB and resize to 128 × 128 with bicubic interpolation. The model author describes a separate custom training set. [Frozen test rows](ut_zappos_rows.txt) · [Test shard](https://huggingface.co/datasets/XuVV/ut-zappos-rl/tree/7b5a3aa97aa46d1b88cf94f244f8bb2d8eac7400/data) | FID and KID |
| Modern architecture | 166 skyscraper and stadium photos selected from an external Pexels-sourced collection after duplicate screening against the known training set. Apply EXIF orientation, convert to RGB and bicubically resize to 32 × 32. [Frozen paths](architecture_images.txt) · [Source collection](https://huggingface.co/datasets/0xgr3y/arch-building-dataset/tree/649a1ae49e5859742fa10776ca8e34e62e0489b2) | FID and KID |
| Wikimedia Commons aurora | 110 ground-level aurora photographs whose Commons capture dates fall after 20 June 2024. Center-crop the 500-pixel thumbnails and resize with bicubic interpolation to the model’s native resolution. [Photographer credits, licenses and source URLs](aurora_photos.csv) | FID and KID |
| CelebA-HQ Mask | The first 500 photographs in the image column of the first test shard. Apply EXIF orientation and resize RGB to 64 × 64 with bicubic interpolation. [Test shard](https://huggingface.co/datasets/eurecom-ds/celeba_hq_mask/tree/f0eca23d9462ad3549451f559805d13d15a679cd/data) | FID and KID |
| LSUN | The complete 300-image bedroom or outdoor-church validation split in archive key order. Each reference preserves its original JPEG bytes. The mirror has no declared image license. [Dataset snapshot](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes) | FID and polynomial KID versus 300 real images |
| HugGAN Anime Faces | 1,000 PNGs selected by a fixed hash order. The evaluator resizes the 100 FastGAN outputs to 64 × 64 with Lanczos and scores on CPU with batches of 32 and KID seed 42. [Dataset](https://huggingface.co/datasets/huggan/anime-faces/tree/67ebcf8c69b45feb3883d695f04227078a6c9da9) | FID and KID |
| WikiArt | 1,000 frozen rows from the [public WikiArt snapshot](https://huggingface.co/datasets/huggan/wikiart/tree/d559852d2b232e0fcf195e775866964f0564f2b5). Both platforms score 100 FastGAN outputs on CPU with batches of 32 and KID seed 42 after Lanczos resize to 256 × 256. The evaluator uses the archived Lanczos pass order. [Frozen rows](wikiart_paintings.csv) | FID and KID |
| iNaturalist domestic cats | 300 manually screened `Felis catus` photographs with user-reported observation dates from 2016–2026. The reference preserves the published large-image bytes and their individual SHA-256 values. [Photographer credits, licenses and source links](inaturalist_cats.csv) | FID and polynomial KID versus 300 real images |
| FFHQ | Published Inception feature means and covariance from 70,000 FFHQ images at 256 × 256. [Reference statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz) | FID against the stored statistics |
| Commons 2025 portraits | 96 face-centered RGB crops from two 2025 WikiPortraits events. [Source records](../commons_portraits/README.md) | FID and KID |
| First-generation Pokémon | Official artwork for Pokédex entries 1–151, composited onto white and resized to 64 × 64. [PokeAPI sprites](https://github.com/PokeAPI/sprites/tree/1b3b7c0a538dd2226ae08d0d2f8955125075bbd4/sprites/pokemon/other/official-artwork) | FID and KID |
| IMDB 2.0 | 100 fixed DICOM images, one per patient. The evaluator streams the official archive and uses the authors' windowing and 512 × 512 letterbox conversion. [IBIA study](https://ibdc.dbt.gov.in/ibia/study_details_print/MAMOS_1000000050/) | CPU FID and KID |
| PEOPLE-ILLUSTRATION-ART | All 333 illustrations from the pinned training shard, separate from the Colage training dataset. Convert to RGB and resize to 256 × 256 with Lanczos. [Reference shard](https://huggingface.co/datasets/iamkaikai/PEOPLE-ILLUSTRATION-ART/tree/c054c3efe2f3f125bdd7ca7e0207884c5ab0176c/data) | CPU FID and KID |

Folder-based KID uses 100 random subsets. The Commons portrait run uses 96 samples per subset with NumPy seed 42. The Pokémon run uses 100 per subset with seed 42. The ImageNet runs use 50 per subset with seed 0. The LSUN bedroom runs use 100 per subset with seed 42. Each model config records the KID seed for its reference set. The FFHQ reference contains summary statistics, so the KID field is null. These comparisons use only 100 generated images. The FFHQ scores describe a cross-dataset comparison for models trained on CelebA-HQ.

The iNaturalist photos have 242 CC BY licenses and 58 CC0 declarations, as recorded by their contributors. Observation dates were not verified against EXIF capture times. Possible overlap with model training data and differences between the training and reference sources limit the interpretation of these cat scores.

NCSN++ Church uses the 300 LSUN church outdoor validation JPEGs. Both platforms generate 100 images with seeds 42–141 and score on the CPU with batches of 8 and KID seed 0.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ncsnpp_church
```

NCSN++ Bedroom scores 100 generated images against the 300 LSUN bedroom validation JPEGs. The CPU scorer uses batches of 8 and KID seed 42.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ncsnpp_bedroom
```

NCSN++ FFHQ 1024 uses the 96 [Commons portrait crops](../commons_portraits/README.md) as its reference set. Both platforms generate one 1024 × 1024 image per seed from 42 through 141. The CPU scorer uses batches of 32 and reports FID as the primary metric. KID uses 100 subsets of 96 images with seed 42.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ncsnpp_ffhq_1024
```

SD Aurora 128 center-crops the 110 Wikimedia Commons aurora photos to 128 × 128 and compares them with 100 generated images. Both platforms use CPU scoring with batches of 8 and KID seed 0.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model sd_aurora_128
```

Score SDE VE EMA CelebA-HQ Mask 64 uses the image field of the first 500 test rows. Both platforms compare 100 outputs with these 64 × 64 references on the CPU using batches of 8 and KID seed 0.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model scoresdeve_ema_celeba_hq_mask64
```

Modern Architecture 32 compares 100 FP32 generations with the frozen 166-photo architecture subset. Both platforms score on the CPU with batches of 8 and KID seed 0.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model modern_architecture_32
```

### GI FastGAN

Both platforms compare 100 generated RGB images with the lowest numbered frame from each of 29 CVC-ClinicDB sequences. The scorer downloads the fixed public sample and uses CPU inference, batch size 32, and KID seed 42. [Frame manifest](clinicdb_frames.jsonl) · [CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model gi_fastgan
```

### JiT-H/32

Both platforms generate 100 golden retriever images with seeds 42 through 141. The scorer resizes each image to 256 × 256 with Lanczos and uses all 50 class 207 JPEGs from the [ImageNet validation split](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256/tree/1bd0400450249a7fe90c0aece37d0d03e7ea956a). ImageNet access terms apply. CPU scoring uses batches of 8 and reports Clean-FID as the primary metric and KID with seed 0.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model jit_h_32
```

### CTM LSUN Bedroom on MetaX C500

Follow the [CTM setup](../../tianyi/platforms/MUXI_C500/ctm_lsun_bedroom/README.md#inference)
to prepare the math tables. The scorer extracts features in batches of 32
from 100 generated samples and 300 validation JPEGs, with KID seed 42.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ctm_lsun_bedroom
```
