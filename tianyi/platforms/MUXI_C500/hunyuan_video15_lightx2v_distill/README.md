# HunyuanVideo 1.5 LightX2V on MetaX C500

This text-to-video checkpoint generates 81 frames at 848 × 480 and 16 fps. It uses four DMD2 steps in BF16, with block and text-encoder CPU offload. C500 runs PyTorch SDPA.

The launcher downloads the distilled checkpoint, the HunyuanVideo base and the text encoders on first use. [LightX2V checkpoint][weights] · [HunyuanVideo base][base] · [Qwen][qwen] · [ByT5][byt5] · [Glyph-SDXL][glyph]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

~~~sh
tianyi/platforms/MUXI_C500/hunyuan_video15_lightx2v_distill/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

The [VBench evaluation][evaluation] scores one clip for each of the 15 frozen prompts and reports the mean across 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video15_lightx2v_distill
~~~

[weights]: https://huggingface.co/lightx2v/Hy1.5-Distill-Models/tree/ce7b5fa526a5d8259edf026a0d7e675c6e358848
[base]: https://huggingface.co/tencent/HunyuanVideo-1.5/tree/9b49404b3f5df2a8f0b31df27a0c7ab872e7b038
[qwen]: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5
[byt5]: https://modelscope.cn/models/google/byt5-small
[glyph]: https://modelscope.cn/models/AI-ModelScope/Glyph-SDXL-v2
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
