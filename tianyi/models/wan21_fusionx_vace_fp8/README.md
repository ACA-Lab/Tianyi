# Wan2.1 FusionX VACE FP8

The workflow runs 20 UniPC steps at guidance 5 and produces 53 frames at 832 × 480 and 16 fps. It encodes the animated WebP frames in H.264 at CRF 23. [Checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE/tree/600d23880cccace571c9f8d03bb884c3066890ea) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_fusionx_vace_fp8/run.sh --image /workspace/tianyi/models/wan21_fusionx_vace_fp8/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_fusionx_vace_fp8/sample.mp4
```

The ten-dimension VBench mean was **0.819910** after encoding the 15 retained A100 WebPs with the same settings as C500 and scoring on CPU. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_fusionx_vace_fp8
```
