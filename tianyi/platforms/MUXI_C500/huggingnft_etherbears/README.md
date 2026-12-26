# HuggingNFT Etherbears on MetaX C500

Etherbears is a Lightweight GAN checkpoint that generates 256 × 256 RGB bear avatars without a text prompt. The C500 runner uses the same public model weights, FP32 precision, batches of 32 and per-image seeds as the A100 reference. [Hugging Face checkpoint](https://huggingface.co/huggingnft/etherbears/tree/37ef575333a144ad86a35e019010a6e11a91fccf)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Run this command from the repository root to save a PNG and its seed manifest under `outputs/etherbears`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_etherbears/run.sh --seed 42 --output-dir /outputs/etherbears
```

The evaluation generates 10,000 images and compares their Inception features with the independent CC0 Nouns collection. It extracts features on C500 in batches of 64 and aggregates FID and KID on the host CPU. The archived FID was 126.210712 on C500 and 126.198388 in the A100 reference. Re-evaluating the original A100 images with the C500 feature extractor and the same reference set gave 126.207728. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_etherbears
```
