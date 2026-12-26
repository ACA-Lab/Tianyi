# OmniDreams on MetaX C500

[OmniDreams](https://huggingface.co/nvidia/omni-dreams-models) generates
a driving video from an initial camera image, a prompt and a sequence of
rendered object boxes. The C500 uses PyTorch attention and rotary embeddings
with the [A100 pipeline](../../../models/omnidreams/README.md). Both use BF16,
two denoising steps, scheduler shift 5 and guidance 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the assigned render node and provide `HF_TOKEN`
with access to the model and [Cosmos Reason1](https://huggingface.co/nvidia/Cosmos-Reason1-7B).
The runner downloads the weights on first use.

The output contains 29 frames at 1280 × 704 and 30 fps.

Example inputs · [driving-initial.jpg](../../../models/omnidreams/driving-initial.jpg) · [driving-condition](../../../models/omnidreams/driving-condition/)

```sh
bash tianyi/platforms/MUXI_C500/omnidreams/run.sh \
  --image /workspace/tianyi/models/omnidreams/driving-initial.jpg \
  --condition /workspace/tianyi/models/omnidreams/driving-condition \
  --prompt 'Driving scene from a front-facing car camera.' \
  --seed 42 --output /outputs/driving.mp4
```

## Evaluation

Prepare the [15 CMHT windows](../../../../evaluation/cmht_omnidreams/README.md)
once using the CUDA Ludus renderer. C500 reads the same images and prompts
as A100. The CPU evaluates subject consistency with DINO and background
consistency with DreamSim.

```sh
python3 -m evaluation.cmht_omnidreams.evaluate_MUXIC500
```
