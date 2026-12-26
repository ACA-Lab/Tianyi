# Animov 512x on MLU590

[Animov 512x](https://huggingface.co/strangeman3107/animov-512x/tree/99b47714abed5d96c1ca9edc640f511b60ca579d) generates anime clips from text. The benchmark uses eight 256 × 256 frames at 8 fps, FP16 weights, 15 DDIM steps and guidance 7.5. The shared A100 configuration adds `anime, ` to the prompt and supplies the negative prompt.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once to reproduce the initial noise. The runner downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/animov_512x/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animov_512x/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animov_512x
```

The MLU generates 15 clips with seeds 42 through 56. VBench scores them on CPU. The mean across 16 dimensions was 0.431529 on MLU590 and 0.431368 on A100.
