# FastWan QAD 1.3B SA2 on MetaX C500

FastWan QAD 1.3B SA2 (M000648) generates short videos from text. The [A100 inference script](../../../models/fastwan_qad_1_3b_sa2/infer.py) downloads the [QAD transformer](https://huggingface.co/FastVideo/FastWan-QAD-1.3B-SA2) and [Wan2.1 base components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) on first use. Both platforms use BF16 with PyTorch SDPA, three steps, guidance 1 and flow shift 3. The native Wan decoder produces 17 frames at 832 × 480 and 24 fps.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/fastwan_qad_1_3b_sa2/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) to generate and score all 15 clips. This comparison covers the A100 BF16 proxy. The authors’ RTX 5090 example uses NVFP4 and SageAttention2++.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastwan_qad_1_3b_sa2
```
