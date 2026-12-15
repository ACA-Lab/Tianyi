# LTX-2.3 Post-Apocalyptic on MetaX C500

The [Post-Apocalyptic LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Post_Apocalyptic_Style_LoRa)
gives [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) videos a weathered,
post-apocalyptic look. The [A100 workflow](../../../models/ltx23_post_apocalyptic/workflow.json)
pairs it at strength 1 with the distilled LoRA at 0.5. It uses eight Euler
ancestral CFG++ steps and CFG 4 to produce 17 frames at 576 × 320 and 24 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your allocated render node. Run from the
repository root. The launcher downloads the checkpoint, both LoRAs and the
[Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2) on first use.
It enables A100-compatible random sampling for the Euler ancestral steps.

```sh
tianyi/platforms/MUXI_C500/ltx23_post_apocalyptic/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx23_post_apocalyptic/sample.mp4
```

## Evaluation

Run [VBench T2V](../../../../evaluation/vbench_t2v/README.md) to generate
one clip for each of the 15 prompts with seeds 42–56. The CPU scorer averages
all 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_post_apocalyptic
```
