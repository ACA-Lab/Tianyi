# Wan14B T2V FusioniX FP16 on MetaX C500

FusioniX uses a Wan 14B transformer to generate video from a text prompt. Both
platforms share the FP16 checkpoint and the same ComfyUI workflow. It uses eight
UniPC steps, the simple schedule, guidance 1 and CPU noise to generate 81 frames
at 1024 × 576 and 16 fps. [FusioniX weights](https://huggingface.co/vrgamedevgirl84/Wan14BT2VFusioniX/tree/b9793a1f84727f2f69bdffecc2f50f0abfa746a6)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the pinned transformer, text encoder and VAE on
first use.

```sh
bash tianyi/platforms/MUXI_C500/wan14b_t2v_fusionix_fp16/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

VBench scores the same 15 prompts as A100. The C500 acceptance score was
**0.706975** across 16 dimensions. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan14b_t2v_fusionix_fp16
```
