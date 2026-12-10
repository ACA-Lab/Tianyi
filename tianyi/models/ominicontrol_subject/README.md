# OminiControl subject_512

Generate a new scene around a reference object with OminiControl and FLUX.1-dev. The recorded A100 route uses BF16, 24 steps and 512 × 512 pixels. [Author implementation](https://github.com/Yuanshi9815/OminiControl) · [Adapter](https://huggingface.co/Yuanshi/OminiControl)

Accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev), set `HF_TOKEN`, and put the reference image in `outputs/`. The launcher uses the shared A100 CUDA 12.4 image and downloads the pinned weights on first use.

Example input · [mug.png](mug.png)

```bash
GPU_ID=0 tianyi/models/ominicontrol_subject/run.sh \
  --image /workspace/tianyi/models/ominicontrol_subject/mug.png \
  --prompt "A product photograph of the reference object on a wooden tabletop." \
  --seed 42 --output /outputs/ominicontrol.png
```

See the [GSO-30 evaluation](../../../evaluation/ominicontrol_gso30/) for the frozen requests and retrieval scoring.
