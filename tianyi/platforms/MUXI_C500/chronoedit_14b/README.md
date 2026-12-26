# ChronoEdit 14B on MetaX C500

[ChronoEdit](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers) edits a
photo by generating a sequence of five frames. The [A100 loader](../../../models/chronoedit.py)
downloads the base checkpoint, keeps the CLIP vision encoder in FP32 and
loads the transformer, text encoder and VAE in BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner resizes the source to 768 × 512 with
Lanczos and saves the final frame.

Example input · [castle.jpg](../../../models/chronoedit_14b/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/chronoedit_14b/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The sampler uses 50 UniPC steps, flow shift 5 and guidance 5 with temporal
reasoning disabled. C500 uses SDPA, model CPU offload and Wan VAE tiling.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the final frame
against the original photo and instruction for 50 edits with seeds 42–91.
The normalized mean was **0.666** on C500 and **0.676** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model chronoedit_14b
```
