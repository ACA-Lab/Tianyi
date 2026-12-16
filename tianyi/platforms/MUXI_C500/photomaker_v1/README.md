# PhotoMaker V1 on MetaX C500

PhotoMaker V1 uses a reference portrait to preserve a person's identity while generating a new image from a text prompt. The C500 shares the [A100 pipeline](../../../models/photomaker_v1/infer.py) and its FP16 settings. It runs 16 Euler steps at 512 × 768 with guidance 5 and starts merging identity features at step 3.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the render node for your allocated card. The first run downloads [SDXL](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and the [V1 adapter](https://huggingface.co/TencentARC/PhotoMaker) from Hugging Face.

Place `img` immediately after the noun that describes the person in the prompt.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
TIANYI_ASSET_DIR=/path/to/portraits bash tianyi/platforms/MUXI_C500/photomaker_v1/run.sh \
  --image /assets/reference.jpg --prompt 'a portrait photo of a person img in a garden' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

The [COCO face identity benchmark](../../../../evaluation/coco_face_identity/README.md) generates 100 portraits with a fixed reference and compares their face embeddings on CPU.

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model photomaker_v1
```
