# HuggingNFT Mini Mutants on MetaX C500

Mini Mutants is a Lightweight GAN checkpoint that generates 256 × 256 RGB avatars from random latents. The C500 entry point shares the A100 FP32 generator and uses the same batch size of 32. It downloads the authors' weights and model configuration. [Hugging Face checkpoint](https://huggingface.co/huggingnft/mini-mutants/tree/10e5e05cc8317b67f31080ecf6775c58b751d872)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Run this command from the repository root to save a PNG and its seed manifest under `outputs/mini_mutants`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_mini_mutants/run.sh --seed 42 --output-dir /outputs/mini_mutants
```

The evaluation samples 10,000 images with seeds 42 through 10,041. It compares their Inception features with those of the independent CC0 Nouns collection and writes FID and KID to `metrics.json`. Archived FID was 141.764183 on C500 and 141.752581 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_mini_mutants
```
