# OpenVid STDiT on MetaX C500

OpenVid STDiT-XL/2 generates short videos from text. It produces 16 frames at 512 × 512 and 8 fps. Both platforms use 50 IDDPM steps, guidance 7, a BF16 denoiser and VAE, and a CPU FP32 T5 encoder. The C500 runner uses PyTorch scaled dot-product attention in place of xFormers. [Published weights](https://huggingface.co/nkp37/OpenVid-1M/tree/93a4247a6f7c9e6b21b24f7b2950ac4c8fc33bda/model_weights) · [A100 runner](../../../models/openvid_stdit/README.md)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the pinned STDiT, VAE and T5 weights on first use. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/openvid_stdit/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/openvid.mp4
```

## Evaluation

The VBench run uses 15 frozen prompts with seeds 42 through 56. The paired evaluation scored **0.738856** on C500 and **0.717664** on the archived A100 videos. [VBench T2V protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model openvid_stdit
```
