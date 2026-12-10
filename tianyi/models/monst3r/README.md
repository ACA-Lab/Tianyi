# MonST3R

Estimate the first view's 3D point map and confidence from two RGB images using the ViT-Large, 512-pixel DPT checkpoint. The model uses a single A100 and CroCo's PyTorch RoPE implementation. [Checkpoint](https://huggingface.co/Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt/tree/1ea2a9eade23a10898ec73be3fd44b5aa4ea0255) · [Author implementation](https://github.com/junyi42/monst3r/tree/574cc77ad278bad582f470e5382624e01f8769a7)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/monst3r/run.sh --first /workspace/tianyi/models/monst3r/kitchen-00.jpg --second /workspace/tianyi/models/monst3r/kitchen-08.jpg --output /outputs/points.npz
python3 evaluation/nyuv2_repeated_frame/evaluate.py --model monst3r
```

The recorded NYUv2 proxy passed frame 000001 as both inputs. The scale-and-shift-aligned AbsRel was **0.05073030665516853** over 196,608 pixels of this one frame. This score measures single-frame depth reconstruction. [Evaluation](../../../evaluation/nyuv2_repeated_frame/README.md)
