# VideoCoF

VideoCoF edits a source video from a text instruction using Wan 2.1 T2V 14B and the FusionX LoRA. The C500 and A100 launchers use BF16, four UniPC steps, 33 source frames and four reasoning frames. The pipeline generates 65 frames and writes the last 33 as the edited video at 10 fps. [Author source](https://github.com/knightyxp/VideoCoF/tree/f45b8009616b3ef8e2024a7da585249b4c74fc2b) · [Weights](https://huggingface.co/XiangpengYang/VideoCoF/tree/766ff88960ec689d86695d96edb8a570ad16cfc0)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. Put `source.mp4` in the local `outputs` directory. The launcher downloads Wan, VideoCoF and FusionX weights from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/videocof/run.sh --video /outputs/source.mp4 \
  --prompt 'Make the cup blue.' --seed 42 --output-dir /outputs/edited
```

The command writes `outputs/edited/gen_source.mp4`. To generate and score the 100-video benchmark subset, use the separate evaluation command. The archived mean CLIP-T logit was 26.95508 on C500 and 26.89797 on A100. [Evaluation](../../../../evaluation/videocof/README.md)

```sh
python3 -m evaluation.videocof.evaluate_MUXIC500 --model videocof
```
