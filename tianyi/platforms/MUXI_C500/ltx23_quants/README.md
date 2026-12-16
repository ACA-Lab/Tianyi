# LTX 2.3 FP8 Quants on MetaX C500

[LTX 2.3 FP8 Quants](https://huggingface.co/Hippotes/LTX-2.3-quants) generates video and audio from a prompt. The [A100 workflow](../../../models/ltx23_quants/workflow.json) uses the FP8 checkpoint, the distilled LoRA at strength 1 and a [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2). It runs eight Euler ancestral CFG++ steps with CFG 1 and exports 121 frames at 960 × 544 and 24 fps.

## Inference

Build the shared image from the repository root and select the assigned card. The launcher downloads all three files from the [pinned revisions](../../../models/ltx23_quants/config.json). C500 uses the A100-compatible random stream for the sampler.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/ltx23_quants/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx23_quants/sample.mp4
~~~

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video tracks of 15 clips with seeds 42 through 56. The reported score is the mean of 16 visual dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_quants
~~~
