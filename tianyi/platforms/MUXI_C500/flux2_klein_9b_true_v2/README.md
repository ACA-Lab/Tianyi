# FLUX.2 Klein 9B True V2 on MetaX C500

True V2 edits a photo with FLUX.2 Klein 9B and uses LCS nodes to adjust sharpness and color.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the two allocated render nodes.
The first run downloads the
[True V2 checkpoint](https://huggingface.co/wikeeyang/Flux2-Klein-9B-True-V2/blob/9c9fe9880029a4e0c4af5ca7d86e83cdb83eea83/Flux2-Klein-9B-True-v2-bf16.safetensors),
[Qwen3 8B text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/blob/1138ce884c8e977cdacacbe779784fec4426bb3f/split_files/text_encoders/qwen_3_8b.safetensors)
and [FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/blob/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965/split_files/vae/flux2-vae.safetensors) from Hugging Face.

Example input · [castle.jpg](../../../models/flux2_klein_9b_true_v2/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_9b_true_v2/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_true_v2/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The first card runs the BF16 diffusion model. The second runs the Qwen3 8B text encoder and VAE. The workflow uses 25 DPM++ 2M steps at CFG 1.0.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs all 50 edits on the same two cards. The judge scores each result on the first card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_true_v2
```
