# RefControl Pose on MetaX C500

[RefControl Pose](https://huggingface.co/thedeoxen/refcontrol-flux-kontext-reference-pose-lora)
guides [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
with a pose drawing. The [A100 preprocessing code](../../../models/refcontrol_pose_kontext_lora/infer.py)
places the 512 × 512 reference photo on the left and the fixed 13-joint
pose on the right. The first run downloads the base model and the LoRA.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Put the [A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`.

Example input · [avatar.png](../../../models/refcontrol_pose_kontext_lora/avatar.png)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/refcontrol_pose_kontext_lora/run.sh \
  --image /workspace/tianyi/models/refcontrol_pose_kontext_lora/avatar.png \
  --prompt 'Place this character in the reference pose.' \
  --seed 42 --output /outputs/pose.png
```

The BF16 pipeline uses LoRA scale 1, 20 steps and guidance 3.5. Automatic
resizing is disabled. The area limit is 524,288 pixels and the output
is 720 × 720.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [ImgEdit](../../../../evaluation/imgedit/README.md)
uses the original 50 instructions and seeds 42–91. The normalized score
was **0.678** on C500 and **0.686** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model refcontrol_pose_kontext_lora
```
