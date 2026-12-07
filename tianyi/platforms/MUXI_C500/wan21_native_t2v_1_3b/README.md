# Wan2.1 Native T2V 1.3B on MetaX C500

Wan2.1 generates a short video from a text prompt. The native Wan sampler uses the same BF16 checkpoint, negative prompt and sampling parameters as A100. It generates 81 frames at 832 × 480 with 50 UniPC steps, shift 8 and guidance 6, then writes a 16 fps MP4. The launcher downloads the [author's checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) on first use.

With the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) built and `MUXI_RENDER_DEVICE` set to the allocated render node, run this from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/wan21_native_t2v_1_3b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_native_t2v_1_3b/sample.mp4
```

Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) to generate the 15 benchmark videos and score them with the VBench CPU judges. The archived mean over 16 dimensions was 0.711370 on C500 and 0.710797 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_native_t2v_1_3b
```
