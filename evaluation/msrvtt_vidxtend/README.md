# MSR-VTT continuation evaluation

The evaluator downloads the 15 frozen source videos from the MSR-VTT
`test_1k` selection with published clips under 20 MB. It trims each clip
to its annotated interval, samples 16 frames at 8 fps and passes the first
eight with the annotation caption. Seeds run from 42 to 56.
[Annotations](https://huggingface.co/datasets/VLM2Vec/MSR-VTT)

The mean PSNR is **12.96001432575204 dB** against the eight observed future
frames, with SSIM **0.403699**. Repeating the last input frame scores
**20.661821 dB**. The pixel comparison covers one observed future per clip.

```sh
bash scripts/run_a100.sh a100-cu124-vidxtend python \
  -m evaluation.msrvtt_vidxtend.evaluate
```

Pass `--score-only` to reuse the generated PNGs.

On MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node. For the clips marked in the sample manifest, the evaluator selects the AVX2 encoder path to reproduce the frozen input and reference frames.

```sh
python3 -m evaluation.msrvtt_vidxtend.evaluate_MUXIC500
```
