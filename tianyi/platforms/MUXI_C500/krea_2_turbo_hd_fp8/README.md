# Krea 2 Turbo HD V1 mixed FP8 on MetaX C500

Krea 2 Turbo HD V1 generates 1280 × 720 images from text with a mixed FP8
denoiser checkpoint, a scaled FP8 Qwen3-VL text encoder checkpoint and
the author's HD VAE. The shared ComfyUI workflow uses BF16 denoising
and VAE decoding, with zero negative conditioning, eight ER-SDE steps
on the simple schedule, CFG 1 and a CPU seed.
[Transformer and VAE](https://huggingface.co/wikeeyang/Krea2-Turbo-HD-V1/tree/4ebaa9abc4145ad1176099e5d7f8d491fc016e34) ·
[Text encoder](https://huggingface.co/Comfy-Org/Krea-2/tree/588feaf955b08b9ac4723eeb751752ab045dba71/text_encoders)

Run from the repository root with the shared C500 image. The first run
downloads the three pinned checkpoint files.

```sh
bash tianyi/platforms/MUXI_C500/krea_2_turbo_hd_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/krea-turbo-hd.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Both
platforms scored 0.96875.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_turbo_hd_fp8
```
