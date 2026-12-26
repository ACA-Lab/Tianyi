# LumiPic HDR

LumiPic loads the step-1750 adapter on the BF16 FLUX.2-klein-base-4B checkpoint. The author's pipeline runs on CUDA at 25 steps and guidance 3. It decodes the prediction to scene-linear HDR with the LogC3 transfer function. The runner saves the half-precision OpenEXR image and a PNG preview using the author's Reinhard tonemapping. [Adapter](https://huggingface.co/oumoumad/LumiPic/tree/d4156159367c56f067e69da71e5ffcdbfe2e1a47) · [Inference and tonemapping](https://github.com/oumad/LumiPic/tree/e5f2083940dd7f3d10ec2442890f9e28c5be3a9d)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/lumipic_hdr/run.sh \
  --image /workspace/tianyi/models/lumipic_hdr/castle.jpg \
  --prompt 'Enhance the colors and preserve the highlights.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model lumipic_hdr
```

Run `M001503-edit-07` used the original 50 ImgEdit source images and seeds 42–91 with the dedicated instruction “Convert this image to HDR” for every image. The Judge scored the author-generated PNG previews under the **adjust** rubric, with a mean of **1.62/5 (0.324)** and zero ordering violations. The archived run used one A100-SXM4-40GB. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
