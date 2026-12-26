# ConsisID-preview on MetaX C500

[ConsisID](https://github.com/PKU-YuanGroup/ConsisID) generates a video from
a reference portrait and a text prompt. The pipeline downloads the
[model and face encoders](https://huggingface.co/BestWishYsh/ConsisID-preview/tree/950bc3f0902db44799e223a12ad972f9c52b341d)
from Hugging Face. It runs 50 BF16 steps with guidance 6 and writes 49 frames
at 720 × 480 and 8 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned C500 render node. On an A100, export the
noise and timestep lookup tables once. Skip the first command if you already
have `a100-trig.npz`.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.consisid_preview.capture
```

Copy `a100-trig.npz` and `consisid-frequencies.npy` to `outputs/` in the
C500 checkout.

Example input · [portrait.jpg](../../../models/consisid_preview/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/consisid_preview/run.sh \
  --reference /workspace/tianyi/models/consisid_preview/portrait.jpg \
  --prompt 'The person walks along a sunlit street.' \
  --seed 42 --output /outputs/generated.mp4
```

## Evaluation

The [evaluator](../../../../evaluation/consisid_vbench/README.md) downloads the
author's second example portrait and uses the same prompt and seed as A100.
The ten VBench dimensions measure video quality on this one example.

```sh
python3 -m evaluation.consisid_vbench.evaluate_MUXIC500
```
