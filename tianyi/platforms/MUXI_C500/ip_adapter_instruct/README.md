# IP-Adapter-Instruct on MetaX C500

IP-Adapter-Instruct edits a source image with a text instruction. The
[shared SDXL runner](../../../models/ip_adapter_instruct/README.md) passes
the instruction as the query and lets the [author's SDK][sdk] supply the
target caption. It produces a 1024 × 1024 image in 30 DDIM steps.

## Inference

Build the [C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the allocated card's render node. The first run
downloads the [adapter][adapter], [SDXL base][base] and [CLIP image encoder][clip]
from Hugging Face.

Example input · [room.jpg](../../../models/ip_adapter_instruct/room.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ip_adapter_instruct/run.sh \
  --image /workspace/tianyi/models/ip_adapter_instruct/room.jpg \
  --prompt 'Change the wall color to blue' \
  --seed 42 --output /outputs/ip_adapter_instruct/room.png
```

## Evaluation

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses the
same 50 images, instructions and device seeds 42–91 as A100. The FP16
pipeline uses text and instruction guidance 5.0, image guidance 1.0
and adapter scale 1.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ip_adapter_instruct
```

With the Transformers 4.51.3 slow image processor, ImgEdit Judge scored
the 50 edits **2.09/5 (0.418)** on C500. The mean includes all 11
responses that violated the rubric's ordering constraint.

[sdk]: https://github.com/unity-research/IP-Adapter-Instruct/tree/57efbe40a4a05d5688a869804244f9312a660efb
[adapter]: https://huggingface.co/CiaraRowles/IP-Adapter-Instruct/tree/62dbb1772a88916fcbc6411a7a5fccfa69c3e684
[base]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b
[clip]: https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c
