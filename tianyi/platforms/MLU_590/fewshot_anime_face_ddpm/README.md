# Few-shot Anime Face DDPM on MLU590

This unconditional DDPM generates 256 × 256 anime faces. Both platforms use the publisher's pinned checkpoint and FP32 scheduler with 1,000 denoising steps. Each sample uses its own seed. [Checkpoint](https://huggingface.co/xchuan/ddpm-fewshot_anime_face/tree/0ef91a9f63278f5ac305cc79b2d8eb089b9f46e6)

## Inference

Run from the repository root with the shared MLU590 image. The launcher downloads the weights and scheduler from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/fewshot_anime_face_ddpm/run.sh \
  --seed 42 --count 4 --output-dir /outputs/anime_faces
```

## Evaluation

The evaluation preserves the A100 run's four 250-image shards and compares the results against all 898 AniGAN testA images. It extracts Inception features on MLU590 and calculates FID and KID in float64 on the CPU. The archived MLU590 run recorded **FID 447.78084** and **KID 0.63478350**. [Reference protocol](../../../../evaluation/anigan_test/README.md#few-shot-anime-face-ddpm)

```sh
python3 evaluation/anigan_test/evaluate_MLU590.py --model fewshot_anime_face_ddpm
```
