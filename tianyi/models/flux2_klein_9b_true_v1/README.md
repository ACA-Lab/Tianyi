# wikeeyang Flux2-Klein-9B-True-V1

The BF16 UNet receives the original instruction, a Qwen 3 8B text encoding and the reference latent. The public Qwen 3 file matches the archived merged encoder byte for byte. The graph scales the source to 1 megapixel using nearest-exact interpolation, then uses 25 euler steps, the simple schedule, CFG 1 and CPU-seeded noise. [Model](https://huggingface.co/wikeeyang/Flux2-Klein-9B-True-V1/tree/da1cb34aaa72f167c3d5fc6bab675a0e41763f53) · [Text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965)

Example input · [castle.jpg](castle.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/flux2_klein_9b_true_v1/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_true_v1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_9b_true_v1
```

Run `M002242-edit-09` scored 50 edits with two A100s visible to ComfyUI. The ImgEdit Judge mean was **3.91/5 (0.782)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
