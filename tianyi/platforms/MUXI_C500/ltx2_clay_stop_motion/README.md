# LTX-2 Clay Stop Motion on MetaX C500

[Clay Stop Motion](https://huggingface.co/oumoumad/clay-stop-motion-lora-ngtvspc)
gives generated videos the look of clay animation. The [A100 workflow](../../../models/ltx19_t2v_workflow.json)
uses the style adapter at strength 1 and the distilled adapter at 0.5.
The first run downloads both adapters, the [LTX-2 19B FP8 checkpoint](https://huggingface.co/Lightricks/LTX-2)
and the [Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your card's render node. Follow the
[lookup table instructions](../pyramid_flow_sd3/README.md#inference)
to save `outputs/a100-trig.npz` for the seven ancestral noise draws.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/ltx2_clay_stop_motion/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/clay.mp4
```

Eight Euler ancestral CFG++ steps at CFG 4 produce 65 frames at 576 × 320
and 24 fps with audio.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. The [VBench proxy](../../../../evaluation/vbench_t2v/README.md)
uses the same 15 prompts as A100 without the `NGTVSPC` trigger, with seeds
42–56. The CPU mean over 16 dimensions was **0.682204** on C500 and
**0.658721** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_clay_stop_motion
```
