# FLUX.2 Klein RefControl Depth on MetaX C500

[RefControl Depth](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-depth-lora/tree/6a3cfaeac4125428486b10a2eabc103b0f119d40)
uses a depth map to preserve the geometry of a reference image during editing.
The runner computes the map on the CPU with
[Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large/tree/c88f92d49d0b635fb6c088199cce0c969807dccc)
and saves it under `outputs/depth/`. The depth weights use the CC BY-NC 4.0 license.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. Export `HF_TOKEN` with access to [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3).

Example input · [castle.jpg](../../../models/klein_refcontrol_depth/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_refcontrol_depth/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_depth/castle.jpg \
  --prompt 'refcontrol, render the castle as a clay model.' \
  --seed 42 --output /outputs/edit.png
```

The BF16 pipeline takes the depth map first and the original image second.
Both inputs are resized to 512 × 512. Sampling uses 30 steps, guidance 4
and CPU-generated noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.750** on C500 and **0.758** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_refcontrol_depth
```
