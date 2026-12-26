# FLUX.2 Klein 9B True V1 on MetaX C500

True V1 uses a reference image and an editing instruction to guide the FLUX.2 Klein 9B model.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the
[True V1 checkpoint](https://huggingface.co/wikeeyang/Flux2-Klein-9B-True-V1/blob/da1cb34aaa72f167c3d5fc6bab675a0e41763f53/Flux2-Klein-9B-True-bf16.safetensors),
[Qwen3 8B text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/blob/1138ce884c8e977cdacacbe779784fec4426bb3f/split_files/text_encoders/qwen_3_8b.safetensors)
and [FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/blob/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965/split_files/vae/flux2-vae.safetensors) from Hugging Face.

Example input · [castle.jpg](../../../models/flux2_klein_9b_true_v1/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_9b_true_v1/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_true_v1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The workflow runs in BF16 with 25 Euler steps, the simple schedule and CFG 1.0. ComfyUI reserves 8 GB of device memory and uses one offload stream.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits and scores each result against the source image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_true_v1
```
