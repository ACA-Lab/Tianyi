# Spectro-2B on MetaX C500

Spectro-2B generates video from text using an LTXV denoiser and VideoVAE0
decoder. The shared A100 workflow uses FP16 T5-XXL text encoding and BF16
denoising and decoding. It generates 33 frames at 512 × 320 and 8 fps
with 30 Euler steps and CFG 3.
[Model weights](https://huggingface.co/SVECTOR-CORPORATION/Spectro-2B/tree/350db784fead964737003d4e1719f42fcf9d42e2) ·
[Text encoder](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The
launcher downloads the weights on first use.

```sh
tianyi/platforms/MUXI_C500/spectro_2b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/spectro.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15
prompts and seeds 42–56 as on A100. The CPU scorer checks all 33 frames
in each video. The 16-dimension mean was 0.41505 on C500 and 0.42422 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model spectro_2b
```
