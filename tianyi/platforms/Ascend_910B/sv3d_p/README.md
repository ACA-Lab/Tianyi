# SV3D_p on Ascend 910B

Accept the [SV3D terms](https://huggingface.co/stabilityai/sv3d) and sign in on the host with `hf auth login`. The runner downloads the checkpoint and turns a segmented RGBA image and 21 camera poses into `generated.mp4`.

```sh
bash tianyi/platforms/Ascend_910B/sv3d_p/run.sh \
    --image /workspace/tianyi/models/sv3d_p/mug.png \
    --camera /workspace/tianyi/models/sv3d_p/orbit.json --seed 42 --output-dir /outputs/sv3d
```

The [GSO-15 evaluation](../../../../evaluation/sv3d_gso15/) downloads the RGB-D data and scores four views per object. Mean PSNR was **15.4616 dB** across 60 views.

```sh
python3 -m evaluation.sv3d_gso15.evaluate_ascend910b
```
