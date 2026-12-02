# Wan2.1 T2V LightX2V Step Distill

The pipeline loads the distilled denoiser and its VAE and text encoder from the same release. LightX2V uses DMD2, PyTorch SDPA, block offload and guidance 1 on one A100. The 15 archived samples decoded at 832 × 480, 81 frames and 16 fps. [Checkpoint](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v/tree/14734f864b35505d8abf94dcca65b96642fa618f)

```sh
bash tianyi/models/wan21_t2v_lightx2v_distill/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_t2v_lightx2v_distill/sample.mp4
```

Run `M001138-t2v-07` scored **0.711687** over the 16 VBench dimensions. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_t2v_lightx2v_distill
```
