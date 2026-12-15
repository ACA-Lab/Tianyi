# TemporalNetXL on MetaX C500

[TemporalNetXL](https://huggingface.co/CiaraRowles/controlnet-temporalnet-sdxl-1.0) edits a video one frame at a time. It conditions SDXL on the previous generated frame and the [Canny edges](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0) of the current source frame.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [SDXL Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and both ControlNets from Hugging Face.

Place the input video at `outputs/source.mp4`. The [A100 configuration](../../../models/temporalnet_xl/config.json) uses FP16, 20 steps and control scales of 0.6 for TemporalNetXL and 0.7 for Canny. The first source frame initializes the sequence unless you supply `--initial-image`.

```sh
bash tianyi/platforms/MUXI_C500/temporalnet_xl/run.sh \
  --video /outputs/source.mp4 --prompt "A snowy forest in watercolor" \
  --seed 42 --output /outputs/edited.mp4
```

## Evaluation

[LOVEU-TGVE](../../../../evaluation/loveu_tgve/README.md) edits 17 frames from each of 15 clips. CLIP compares eight frames per video with the target caption.

```sh
python3 -m evaluation.loveu_tgve.evaluate_MUXIC500 --model temporalnet_xl
```
