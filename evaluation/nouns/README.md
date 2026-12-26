# Cross-collection FID and KID on CC0 Nouns

[Dataset selection and metric rationale](../README.md#distribution-comparisons-with-clean-fid)

You can generate the frozen outputs and score them in separate invocations.

```sh
python3 evaluation/nouns/evaluate.py --model huggingnft_alpacadabraz --generate-only
python3 evaluation/nouns/evaluate.py --model huggingnft_alpacadabraz --score-only
```

```sh
python3 evaluation/nouns/evaluate.py --model huggingnft_alpacadabraz
```

This evaluation generates 10,000 unconditional images with seeds 42 through 10,041. The reference consists of every row of the pinned CC0 Nouns training split. Each 320 × 320 reference image is converted to RGB and downsampled to 32 × 32 with nearest-neighbour interpolation; all 49,859 rasters are distinct. The evaluator checks an ordered digest of the decoded reference pixels against the archived sequence. [Reference Parquet](https://huggingface.co/datasets/m1guelpf/nouns/blob/505bb434cc751d0b5158ae82f368a7c63e7a94c6/data/train-00000-of-00001-72206f7d9a3e29b2.parquet)

Each model specifies its feature raster. The 32 × 32 protocol resizes generated images to the reference size. The 256 × 256 protocol resizes both the generated images and the 32 × 32 reference art to 256 × 256 with nearest-neighbour interpolation. Both use the 2,048-dimensional pool3 output of the canonical pytorch-fid InceptionV3 with its internal normalization and resize. Reference features are cached separately by pixel sequence and Inception weights in the Torch cache. [Inception implementation and weights](https://github.com/mseitzer/pytorch-fid/tree/v0.3.0)

The report contains FID and the mean and sample standard deviation of unbiased cubic-polynomial KID on 100 pairs of independently sampled 1,000-image subsets (NumPy RandomState seed 42). Lower values indicate closer distributions under the chosen representation. These descriptive scores compare distinct collections, whose training membership overlap has not been audited.

The command writes native PNGs and their seed manifest under `outputs/<model>/nouns/generated/` and saves `metrics.json` in the parent directory.

## MetaX C500

C500 runs save the images and seed manifest in `outputs/<model>/nouns_muxic500/generated/` and write `metrics.json` in the parent directory. Use `--output-dir` to choose another directory for both.

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Alpacadabraz and Azuki extract Inception features from 32 × 32 images in batches of 128. The other HuggingNFT models use 256 × 256 images and a feature batch size of 64. By default the evaluator extracts features and computes KID on C500. Bored Ape Yacht Club and Etherbears compute KID on the host CPU, as in their archived rescores. CryptoAdz, NFTrex and TrippyToadz run the entire scorer on the host CPU. On the first run, the evaluator builds the reference feature cache using the public Nouns Parquet. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_alpacadabraz
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_azuki
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_boredapeyachtclub
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cryptoadz
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cryptopunks
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cryptoskulls
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cyberkongz
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_dooggies
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_etherbears
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_hapeprime
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_mini_mutants
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_nftrex
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_theshiboshis
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_trippytoadznft
```

### CryptoGAN on MetaX C500

[CryptoGAN](../../tianyi/platforms/MUXI_C500/crypto_gan/README.md) uses
seeds 42–10041. The evaluator downloads [CC0 Nouns](https://huggingface.co/datasets/m1guelpf/nouns),
resizes the white-background RGB images to 32 × 32 by nearest neighbor
and extracts Inception features in batches of 64 on C500.

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model crypto_gan
```

Across 10,000 generated and 49,859 reference images, FID was **187.022709**
and KID was **0.224519 ± 0.003495**. The evaluator writes both metrics
to `outputs/crypto_gan/nouns_muxic500/metrics.json`.

## Ascend 910B

The generator runs in FP32 with HF32 disabled. NumPy approximates the A100 Philox draws for seeds 42 through 10,041. Inception processes 64 images per NPU batch, including the 32 × 32 runs, as in the [A100 baseline](https://github.com/ACA-Lab/Tianyi/blob/8c3f852f384c6cad2c6a218bdf0b6194da29072c36b87efd98999e3e0c3e573e/evaluation/nouns/_score.py#L44). FID and KID run on CPU.

```sh
python3 -m evaluation.nouns.evaluate_ascend910b --model huggingnft_boredapeyachtclub
```

Use `--generate-only` and `--score-only` to run the two stages separately. Both use `outputs/<model>/nouns-ascend910b/` by default.
