# Few-shot Anime Face DDPM

Sample 256 × 256 images with the [published DDPM checkpoint](https://huggingface.co/xchuan/ddpm-fewshot_anime_face/tree/0ef91a9f63278f5ac305cc79b2d8eb089b9f46e6) and its 1,000-step schedule.

```bash
bash tianyi/models/fewshot_anime_face_ddpm/run.sh --seed 42 --count 4 --output-dir /outputs/anime_faces
```

See the [AniGAN evaluation](../../../evaluation/anigan_test/#few-shot-anime-face-ddpm) for the full reference split and archived scores.
