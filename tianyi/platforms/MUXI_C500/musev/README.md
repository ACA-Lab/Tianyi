# MuseV ReferenceNet on MetaX C500

[MuseV](https://huggingface.co/TMElyralab/MuseV) turns a text prompt into
a short video. ReferenceNet uses the first image to guide the rest of the
clip. The C500 runs the [A100 pipeline](../../../models/musev/infer.py) in
FP16 with PyTorch scaled dot product attention.

## Generate a clip

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from
the repository root. The first run downloads the published ReferenceNet
and MajicMix Real v6 weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/musev/run.sh \
  --prompt "A paper boat drifting down a stream" --seed 42 --output /outputs/musev.mp4
```

The first image uses 30 Euler steps with guidance 7.5. Video generation
uses 10 steps with guidance 3.5. The output has 12 frames at 512 × 320
and plays at 12 fps.

## Evaluate on VBench

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model musev
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores 15 clips
on CPU and averages all 16 dimension scores.

With the same CPU scorer, the mean VBench scores were 0.711339 on A100
and 0.712391 on C500.
