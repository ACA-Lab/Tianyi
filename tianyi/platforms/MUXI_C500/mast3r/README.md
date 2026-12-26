# MASt3R on MetaX C500

MASt3R estimates relative camera rotation and translation direction from two images. It predicts both image orders at size 512, matches reciprocal descriptors, and uses its focal estimates in an Essential Matrix RANSAC solver. The launcher downloads the same metric checkpoint used on A100. [MASt3R source](https://github.com/naver/mast3r/tree/f5209afc300cec36239a7ac992263f36847bbba0) · [Checkpoint](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric/tree/06e7259f34c3060f322df5cb0c7b9094f57e41fc) · [Checkpoint terms](https://github.com/naver/mast3r/blob/f5209afc300cec36239a7ac992263f36847bbba0/CHECKPOINTS_NOTICE)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [kitchen-00.jpg](../../../models/mast3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/mast3r/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/mast3r/run.sh \
  --images /workspace/tianyi/models/mast3r/kitchen-00.jpg \
           /workspace/tianyi/models/mast3r/kitchen-08.jpg \
  --output /outputs/pose.jsonl
```

The [CO3D evaluation](../../../../evaluation/mast3r_co3d/README.md) scores four held-out view pairs in each of ten scenes and reports pose AUC at 30°.

```sh
python3 -m evaluation.mast3r_co3d.evaluate_MUXIC500
```
