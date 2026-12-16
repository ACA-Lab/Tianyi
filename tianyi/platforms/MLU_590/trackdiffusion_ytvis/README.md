# TrackDiffusion YTVIS on MLU590

[TrackDiffusion](https://github.com/pixeli99/TrackDiffusion/tree/a5258136604621ae5a41ffafd338cb29812dee7c) can guide objects along tracks. This text-to-video run keeps all 20 track slots empty. The launcher downloads the [ModelScope UNet](https://huggingface.co/pengxiang/trackdiffusion_ytvis/tree/d5a6bc0c500da9a341e78c26cd93dcc476775c00/modelscope_ft/unet), SD 1.5 VAE and OpenAI CLIP from the [pinned Hugging Face revisions](../../../models/trackdiffusion_ytvis/config.json).

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The FP16 pipeline uses 50 PNDM steps with guidance 1.2. It writes 16 frames at 384 × 256 and 8 fps.

```sh
bash tianyi/platforms/MLU_590/trackdiffusion_ytvis/run.sh --prompt 'A dog crossing a field' --seed 42 --output /outputs/trackdiffusion.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips with seeds 42–56. The mean across 16 dimensions was **0.437299** on MLU590 and **0.450205** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model trackdiffusion_ytvis
```
