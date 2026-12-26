# Reloc3r-512 on MetaX C500

Reloc3r estimates the transform from the second camera to the first. The C500 and A100 runs use the same 512-pixel input setting, FP32 inference with TF32 matrix multiplication enabled, and the author's PyTorch RoPE implementation. [Hugging Face checkpoint](https://huggingface.co/siyan824/reloc3r-512/tree/55014aae1798ec830df51d7d2cd47c41f4388187)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and place the input images in the directory mounted at `/outputs`. The output NPZ contains one transform and the corresponding indices for each unordered image pair. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/reloc3r_512/run.sh --images /outputs/view1.jpg /outputs/view2.jpg --output /outputs/poses.npz
```

Evaluation uses all 28 view pairs in each of 25 CO3D scenes. The archived mean pose AUC@20° was 0.834222 on C500 and 0.834220 on A100. [Dataset and scoring](../../../../evaluation/co3d_reloc3r/README.md)

```sh
python3 -m evaluation.co3d_reloc3r.evaluate_MUXIC500 --model reloc3r_512
```
