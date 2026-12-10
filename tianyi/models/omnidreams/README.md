# OmniDreams

Generate a 1280 × 704 video from an initial RGB image, a prompt, and 29 numbered Ludus condition images at 30 fps. The A100 launcher uses the archived FlashDreams pipeline with Torch 2.11 and CUDA 12.8 in the shared CUDA image. Accept the checkpoint access terms on Hugging Face and pass a token with access via `HF_TOKEN`. [OmniDreams checkpoint](https://huggingface.co/nvidia/omni-dreams-models) · [Cosmos Reason1 encoder](https://huggingface.co/nvidia/Cosmos-Reason1-7B)

Example inputs · [driving-initial.jpg](driving-initial.jpg) · [driving-condition](driving-condition/)

The sample includes a synthetic road image and 29 projected vehicle-box renders.

```bash
GPU_ID=0 tianyi/models/omnidreams/run.sh \
    --image /workspace/tianyi/models/omnidreams/driving-initial.jpg --condition /workspace/tianyi/models/omnidreams/driving-condition \
    --prompt "Driving scene from a front-facing car camera." \
    --seed 42 --output /outputs/driving.mp4
```

## Evaluation

```bash
GPU_ID=0 python3 -m evaluation.cmht_omnidreams.evaluate
```

The evaluator fetches selected frames and label ranges from the [CMHT dusk-clear drive](https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/files/?p=%2Fdrive_dusk_clear_0.zip&dl=1). It uses 15 non-overlapping windows with visible boxes and synchronized camera and LiDAR timestamps. The initial camera image is paired with the generated clip. The Ludus renderer uses the observed relative boxes and a fixed camera.

The archived 15-clip run scored **0.9840141719** for VBench-I2V subject consistency (DINO) and **0.9640925938** for background consistency (DreamSim). These are CMHT condition-consistency proxy scores. The source data have no published held-out split or HD map, and some clips show weak motion and distorted moving objects.
