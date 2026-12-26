# AnimateDiff Motion LoRA Pan Right on MetaX C500

[Pan Right](https://huggingface.co/guoyww/animatediff-motion-lora-pan-right)
pans the camera to the right in AnimateDiff videos. The
[A100 configuration](../../../models/animatediff_lora_pan_right/config.json)
pairs Motion Adapter v1.5.2 with Realistic Vision V5.1 and the MSE VAE.
The LoRA runs at strength 1.0 with FP16 weights, 25 DDIM steps and guidance 7.5.

## Inference

Build the shared image and select one card using the
[C500 setup](../whitebox_cartoonizer/README.md). Run from the repository root.
The first run downloads the checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/animatediff_lora_pan_right/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/pan-right.mp4
```

The output is a 16-frame, 512 × 512 video at 8 fps.

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_pan_right
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 fixed prompts
and seeds 42–56. The pipeline initializes a CPU generator for each clip.
The judges run on CPU after generation.
