# HuggingNFT Bored Ape Yacht Club on MetaX C500

This Lightweight GAN checkpoint generates 256 × 256 RGB ape avatars from random latent vectors. Both C500 and A100 use the authors' public checkpoint, an FP32 generator, and a batch size of 32. [Hugging Face checkpoint](https://huggingface.co/huggingnft/boredapeyachtclub/tree/0155d130b2951e3ed4889e4773d804a5979a8734)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. From the repository root, run the following command to write a PNG and its seed manifest under `outputs/boredapeyachtclub`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_boredapeyachtclub/run.sh --seed 42 --output-dir /outputs/boredapeyachtclub
```

Evaluation compares 10,000 generated images with 49,859 CC0 Nouns images at 256 × 256. The accepted C500 rescore used the archived A100 reference features and produced FID 375.033316 and KID 0.505986. The A100 reference was 375.048746 and 0.506018. A fresh evaluation builds its reference cache from the public Nouns dataset. [Data and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_boredapeyachtclub
```
