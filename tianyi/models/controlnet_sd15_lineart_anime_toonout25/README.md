# lllyasviel/control_v11p_sd15s2_lineart_anime

M001178 uses the SD 1.5 EMA checkpoint, its CLIP text encoder and a dedicated ControlNet. Inference runs on one A100 at 512 × 512 with FP16, 20 UniPC steps and CFG 7. [ControlNet weights](https://huggingface.co/lllyasviel/control_v11p_sd15s2_lineart_anime/tree/9c03a1c4f055643faa78f5b6869189642b5b8f66)

The 25 held-out ToonOut character images comprise 15 action and 10 pose examples, selected from the test archives in filename order. Each uses the prompt “anime style illustration of a character” and a seed from 42 through 66. LineartAnimeDetector produces white-line conditions and detects the generated lines. The reported mean F1 allows a two-pixel elliptical tolerance. The images are CC BY 4.0, credited to Muratori, Seytre and collaborators. [ToonOut dataset](https://huggingface.co/datasets/joelseytre/toonout/tree/75aa491e642ad7259780f9ec5a10e89bd30c3a5b) · [Anime line detector weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

Example input · [avatar-line.png](avatar-line.png)

```sh
bash tianyi/models/controlnet_sd15_lineart_anime_toonout25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_lineart_anime_toonout25/avatar-line.png \
  --prompt 'Anime illustration of a smiling character.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_lineart_anime_toonout25
```

Archived run `M001178-anime25-20261128` scored **0.7519318204** across 25 images.
