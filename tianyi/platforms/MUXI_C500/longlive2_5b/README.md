# LongLive 2.0 5B on MetaX C500

LongLive 2.0 5B is a causal text-to-video model built on Wan 2.2.
The workflow samples eight latent frames in BF16 with four denoising
steps, guidance 1 and a timestep shift of 5. It exports 29 frames
at 1280 × 704 and 24 fps.

With the shared C500 image and an allocated render node, run from the
repository root.

```sh
tianyi/platforms/MUXI_C500/longlive2_5b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/longlive2.mp4
```

The launcher downloads the public checkpoint and Wan dependencies on first
use. [LongLive checkpoint](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B/tree/8521079b863720a57c1a8d9b19c8d9e6ccb04c0f) · [Wan 2.2](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model longlive2_5b
```

The evaluator generates one clip per frozen VBench prompt, checks that
all 15 clips have 29 frames, and averages 16 dimensions on CPU.
[Evaluation setup](../../../../evaluation/vbench_t2v/README.md)
