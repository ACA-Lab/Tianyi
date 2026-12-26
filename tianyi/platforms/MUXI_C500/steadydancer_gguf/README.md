# SteadyDancer Q6_K on MetaX C500

SteadyDancer animates a reference image using poses from a video. This
workflow uses the [Q6_K checkpoint][weights] and [Wan encoders][wan]
with BF16 compute, 40 UniPC steps, guidance 5 and flow shift 5. The same
pose video drives both conditioning branches at 480 × 832 and 16 fps.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the
allocated render node.

Example inputs · [sample-request.jsonl](../../../models/steadydancer_gguf/sample-request.jsonl) · [full-person.jpg](../../../models/steadydancer_gguf/full-person.jpg) · [dancer-pose.mp4](../../../models/steadydancer_gguf/dancer-pose.mp4)

```sh
tianyi/platforms/MUXI_C500/steadydancer_gguf/run.sh \
  --requests /workspace/tianyi/models/steadydancer_gguf/sample-request.jsonl
```

The [X-Dance evaluation][evaluation] uses the same 15 pairs and seeds as
A100 and averages nine VBench I2V dimensions.

```sh
python3 -m evaluation.steadydancer_xdance.evaluate_MUXIC500
```

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[weights]: https://huggingface.co/MCG-NJU/SteadyDancer-GGUF/tree/1dca5b5ff360d7d44f565839eb0910d6b83fb902
[wan]: https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P/tree/8823af45fcc58a8aa999a54b04be9abc7d2aac98
[evaluation]: ../../../../evaluation/steadydancer_xdance/README.md
