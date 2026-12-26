# RefControl Pose Kontext LoRA

For each request the runner resizes the original RGB reference to 512 × 512 and places it beside the same 512 × 512 synthetic pose drawing. The thirteen joint positions and twelve colored segments are frozen in [config.json](config.json). The reference is on the left and the pose is on the right. Generation uses the original fixture prompt, 20 steps, guidance 3.5, the named LoRA at scale 1, disabled automatic resizing, a maximum area of 524,288 pixels, a 720 × 720 output and the fixture’s CUDA seed. The model runs in the archived BF16 FLUX.1 Kontext stack with Diffusers 0.39.0 and Transformers 4.56.0. [LoRA revision](https://huggingface.co/thedeoxen/refcontrol-flux-kontext-reference-pose-lora/tree/34dbf37679158c536eb89ad822b2780bb418c1bb) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/refcontrol_pose_kontext_lora/run.sh \
  --image /workspace/tianyi/models/refcontrol_pose_kontext_lora/avatar.png \
  --prompt 'Place this character in the reference pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model refcontrol_pose_kontext_lora
```

Archived run `M002065-edit-07` generated and scored all 50 images. Its ImgEdit Judge mean was **3.43/5 (0.686)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
