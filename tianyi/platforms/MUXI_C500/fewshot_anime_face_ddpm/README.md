# Few-shot Anime Face DDPM on MetaX C500

This unconditional DDPM generates 256 × 256 anime faces. C500 and A100 load the same published FP32 weights and run the DDPM scheduler for 1,000 steps. The C500 runtime uses PyTorch attention. [Published checkpoint](https://huggingface.co/xchuan/ddpm-fewshot_anime_face/tree/0ef91a9f63278f5ac305cc79b2d8eb089b9f46e6)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. This command generates the first four evaluation seeds in one batch.

```sh
bash tianyi/platforms/MUXI_C500/fewshot_anime_face_ddpm/run.sh --seed 42 --count 4 --output-dir /outputs/anime-faces
```

The [AniGAN evaluation](../../../../evaluation/anigan_test/README.md#few-shot-anime-face-ddpm) preserves the four 250-image shards and batch size of four used in the original benchmark. It compares the 1,000 outputs with all 898 testA reference images using CPU Inception features. In the common CPU scoring environment, FID was 446.9796 for the C500 archive and 448.4413 for the A100 archive. [AniGAN dataset](https://github.com/bing-li-ai/AniGAN#datasets)

```sh
python3 -m evaluation.anigan_test.evaluate_MUXIC500
```
