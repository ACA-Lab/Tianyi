# Tune-A-VideKO Disney on MLU590

[Tune-A-VideKO Disney](https://huggingface.co/kyujinpy/Tune-A-VideKO-disney/tree/74f1980cbebb508571ff8cc878897c7341b59474) generates short animated clips from text. Its temporal UNet processes 14 frames at 512 × 512. The A100 and MLU590 runners use FP16, 50 PNDM steps and guidance 7.5, then write an MP4 at 8 fps.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/tuneavideko_disney/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/tuneavideko_disney/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model tuneavideko_disney
```

The runner generates 15 clips on MLU590 with seeds 42 through 56. VBench scores the clips on CPU. The mean across 16 dimensions was 0.534521 on MLU590 and 0.540191 on A100.
