# Singularity LTX-2.3 OmniCine V1 on MetaX C500

OmniCine V1 is a LoRA for cinematic image-to-video generation with LTX-2.3.
The workflow uses eight Euler ancestral CFG++ steps with guidance 1,
LoRA strength 0.7 and first-frame strength 0.9. It unloads the denoiser
before tiled VAE decoding. Each video has 33 frames at 512 × 896 and
24 fps, with generated audio.

## Inference

The [A100 workflow](../../../models/singularity_ltx23_omnicine/workflow.json) uses the
[adapter](https://huggingface.co/WarmBloodAban/Singularity-LTX-2.3_OmniCine_V1),
[LTX-2.3 checkpoint](https://huggingface.co/Lightricks/LTX-2.3) and
[Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2) from Hugging Face.
The launcher downloads them on first use.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bear.jpg](../../../models/singularity_ltx23_omnicine/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/singularity_ltx23_omnicine/run.sh \
  --image /workspace/tianyi/models/singularity_ltx23_omnicine/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/singularity_ltx23_omnicine/sample.mp4
```

## Evaluation

Run the [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md#metax-c500)
to generate videos for the 15 fixed image and prompt pairs and score the ten
video dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model singularity_ltx23_omnicine
```
