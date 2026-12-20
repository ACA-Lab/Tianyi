# FastHunyuan Q4_0 on MetaX C500

FastHunyuan generates video from text in six Euler steps. The
[A100 workflow](../../../models/fast_hunyuan_q4_0/workflow.json) uses the
simple schedule, shift 17 and CFG 7. It produces 97 frames at 960 × 544
and 24 fps.

Use the shared C500 image on a host with AVX-512F and AVX-512DQ for
the BF16 image and time projections. Set `MUXI_RENDER_DEVICE` to your
assigned render node. The launcher downloads the [Q4_0 transformer](https://huggingface.co/city96/FastHunyuan-gguf),
[text encoders](https://huggingface.co/calcuis/hunyuan-gguf) and
[BF16 VAE](https://huggingface.co/Kijai/HunyuanVideo_comfy) on first use.

```sh
bash tianyi/platforms/MUXI_C500/fast_hunyuan_q4_0/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one
clip per prompt for seeds 42–56 and averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fast_hunyuan_q4_0
```
