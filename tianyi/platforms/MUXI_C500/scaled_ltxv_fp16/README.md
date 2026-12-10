# Scaled LTXV FP16 on MetaX C500

Scaled LTXV generates 97 frames at 768 × 512 and 24 fps from a text prompt.
The shared workflow samples with a BF16 denoiser and VAE and an FP16 T5
encoder. It uses 30 res_multistep steps and guidance 3, then encodes the
rendered frames as H.264. [Publisher weights](https://huggingface.co/convertor/scaled-ltxv/tree/77af4c6351d5d301b474a99c165c84f61bb39b35)
· [T5 encoder](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5)

Build the shared image from the repository root and set the render node
for your C500. The launcher downloads the pinned weights.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/scaled_ltxv_fp16/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/scaled-ltxv.mp4
```

Evaluation generates one video for each of the same 15 prompts and seeds as
A100 and scores them across the 16 VBench dimensions on CPU.
[VBench fixtures and setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model scaled_ltxv_fp16
```
