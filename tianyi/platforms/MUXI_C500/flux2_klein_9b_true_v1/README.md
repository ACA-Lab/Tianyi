# FLUX.2 Klein 9B True V1 on MetaX C500

True V1 uses a reference image and an editing instruction to guide the FLUX.2 Klein 9B model.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_9b_true_v1/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the building into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The workflow runs in BF16 with 25 Euler steps, the simple schedule and CFG 1.0. ComfyUI reserves 8 GB of device memory and uses one offload stream.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits and scores each result against the source image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_true_v1
```
