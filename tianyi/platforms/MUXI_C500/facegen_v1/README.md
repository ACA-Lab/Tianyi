# FaceGen v1 on MetaX C500

FaceGen v1 is a DCGAN that generates 128×128 RGB portraits from a 128-dimensional Gaussian latent. Both platforms use the same FP32 weights and save each portrait with per-image normalization. [Hugging Face checkpoint](https://huggingface.co/LH-Tech-AI/FaceGen-v1/tree/0a0cf6cf3ffb0ea0c5d333ba345cf138b194f613)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner saves a PNG for each requested seed. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/facegen_v1/run.sh --seed 42 --output-dir /outputs/facegen
```

The evaluation compares 100 generated portraits with 96 reference crops from Wikimedia Commons. The archived Clean-FID was 254.483293 on C500 and 254.419698 on A100. Replaying the C500 archive with the original scorer gave 254.425270. [Reference portraits](../../../../evaluation/commons_portraits/README.md) · [Scoring](../../../../evaluation/clean_fid/README.md)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model facegen_v1
```
