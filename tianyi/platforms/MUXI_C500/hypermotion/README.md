# HyperMotion on MetaX C500

[HyperMotion](https://huggingface.co/shuolin/HyperMotion) animates a portrait using a pose video and a text description. The shared C500 image includes the [author's pipeline](https://github.com/vivoCameraResearch/Hyper-Motion). The launcher downloads the model and the [UMT5 tokenizer](https://huggingface.co/google/umt5-xxl) on first use.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card.

Example inputs · [sample-request.jsonl](../../../models/hypermotion/sample-request.jsonl) · [full-person.jpg](../../../models/hypermotion/full-person.jpg) · [dancer-pose.mp4](../../../models/hypermotion/dancer-pose.mp4)

~~~sh
bash tianyi/platforms/MUXI_C500/hypermotion/run.sh \
  --requests /workspace/tianyi/models/hypermotion/sample-request.jsonl
~~~

The [shared sampling configuration](../../../models/hypermotion/config.json) uses 15 FlowMatch Euler steps, guidance 6 and a 480 × 832 portrait frame. The pipeline requests 33 frames and drops the first, saving 32 frames at 16 fps to `outputs/hypermotion-sample.mp4`.
## Evaluation

Run the [X-Dance evaluation](../../../../evaluation/hypermotion_xdance/README.md) to measure subject consistency over 15 clips.

~~~sh
python3 -m evaluation.hypermotion_xdance.evaluate_MUXIC500
~~~
