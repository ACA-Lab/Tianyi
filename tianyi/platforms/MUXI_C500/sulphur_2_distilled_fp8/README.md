# Sulphur 2 Distilled FP8 on MetaX C500

[Sulphur 2](https://huggingface.co/Civitai/Sulphur-2-distilled-fp8) generates a video and a synchronized audio track from a prompt. The [A100 workflow](../../../models/sulphur_2_distilled_fp8/workflow.json) uses eight Euler ancestral CFG++ steps with CFG 1 and a fixed sigma schedule. C500 computes audio and cross-modal attention in FP32, then returns the results in BF16.

## Inference

Build the shared image from the repository root and select the assigned card. The first run downloads the mixed FP8 checkpoint and [Gemma 3 encoder](https://huggingface.co/Comfy-Org/ltx-2) using the [shared configuration](../../../models/sulphur_2_distilled_fp8/config.json).

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/sulphur_2_distilled_fp8/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/sulphur_2_distilled_fp8/sample.mp4
~~~

The clip contains 65 frames at 576 × 320 and 24 fps.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) runs each of the 15 prompts in a separate ComfyUI process with seeds 42 through 56. It scores the video tracks across 16 dimensions on C500.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sulphur_2_distilled_fp8
~~~
