# Wan-Alpha ComfyUI on MetaX C500

Wan-Alpha generates a transparent animation from a text prompt. The
shared Wan 2.1 14B workflow uses the LightX2V distillation LoRA and the
Wan-Alpha LoRA, then decodes color and opacity separately. It runs four
UniPC steps at guidance 1 and produces 33 frames at 832 × 480 and 16 fps.

Set `MUXI_RENDER_DEVICE` to the allocated card's render node and run from
the repository root with the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).
The launcher downloads [Wan-Alpha](https://huggingface.co/htdong/Wan-Alpha_ComfyUI/tree/388ad5e8edf7d6e8a4fae6635013824bdd883da3),
[Wan 2.1 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4),
[LightX2V LoRA](https://huggingface.co/Kijai/WanVideo_comfy/tree/8260d429d19fd7a72304cad059160b95d843913f/Lightx2v)
and the [UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d/split_files/text_encoders)
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/wan_alpha_comfy/run.sh \
  --prompt 'A paper butterfly flaps its wings' --seed 42 \
  --output /outputs/wan-alpha.mp4
```

The MP4 composites the animation over a checkerboard. The ZIP next to
it contains the RGBA PNG frames. [VBench-T2V](../../../../evaluation/vbench_t2v/README.md)
scores the previews for the 15 frozen prompts at seeds 42–56 and reports
the mean over 16 dimensions on CPU. The paired scores were 0.62305 on
C500 and 0.61902 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_alpha_comfy
```
