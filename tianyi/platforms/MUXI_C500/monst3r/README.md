# MonST3R on MetaX C500

MonST3R estimates a 3D point map and confidence for the first of two RGB images.
Both launchers use the FP32 ViT-Large DPT checkpoint, the 512-pixel input
processing and CroCo's PyTorch RoPE.
[Checkpoint](https://huggingface.co/Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt/tree/1ea2a9eade23a10898ec73be3fd44b5aa4ea0255)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [kitchen-00.jpg](../../../models/monst3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/monst3r/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/monst3r/run.sh \
  --first /workspace/tianyi/models/monst3r/kitchen-00.jpg \
  --second /workspace/tianyi/models/monst3r/kitchen-08.jpg --output /outputs/points.npz
```

The evaluation passes the same NYUv2 image twice and scores the first point map
against the reference depth after a least-squares scale and shift fit.
[NYUv2 evaluation](../../../../evaluation/nyuv2_repeated_frame/README.md)

```sh
python3 -m evaluation.nyuv2_repeated_frame.evaluate_MUXIC500 --model monst3r
```
