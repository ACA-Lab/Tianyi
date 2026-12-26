# CutAway on MetaX C500

CutAway is a textual inversion embedding for drawing buildings and objects
in cross section. The first run downloads the [embedding from Hugging Face](https://huggingface.co/Conflictx/CutAway/tree/7bc177b4c2e33463f8f1bd74d5372b1f3588ef21)
and [Stable Diffusion 2.1 from ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1/files).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the
repository root. Place the [shared noise table](../pyramid_flow_sd3/README.md#inference)
in `outputs/a100-trig.npz` so C500 can reproduce the initial noise from
each A100 seed. Include `CutAway` in the prompt to activate the six
learned vectors.

```bash
bash tianyi/platforms/MUXI_C500/cutaway/run.sh \
  --prompt 'a small castle on a hill, CutAway, detailed illustration' --seed 42 \
  --output /outputs/cutaway/castle.png
```

The [A100 configuration](../../../models/cutaway/config.json) uses FP16
at 512 × 512, four DDIM steps, guidance 7.5 and a seeded device generator.
The negative prompt stays empty. On C500, CLIP uses causal attention and the UNet
adds convolution biases after the FP16 matrix product.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on all 553 prompts.
The evaluator adds `, CutAway` to each prompt for generation only.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cutaway --full
```

The runner saves images and scores under `outputs/cutaway/geneval553_muxic500/`.
Add `--score-only` to score the saved images again.
