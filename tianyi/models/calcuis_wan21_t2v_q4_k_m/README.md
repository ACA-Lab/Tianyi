# Calcuis Wan2.1 T2V 14B Q4_K_M

The workflow loads the publisher’s Q4_K_M transformer and FP16 UMT5 encoder, plus the FP32 Wan VAE from Kijai. It samples with UniPC, 50 steps, CFG 5 and shift 5. [Publisher weights](https://huggingface.co/calcuis/wan-gguf/tree/a06b67e9de7a93117b8734c24bcae740dfd2cdad) · [VAE](https://huggingface.co/Kijai/WanVideo_comfy/blob/b4fde5290d401dff216d70a915643411e9532951/Wan2_1_VAE_fp32.safetensors)

```sh
bash tianyi/models/calcuis_wan21_t2v_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_wan/video.mp4
```

Run `M000327-t2v-05` generated 15 clips at 832 × 480 and 16 fps. The native graph produced **81 frames** per clip. The formal contract required 125 frames. The separate diagnostic run `M000327-vbench16-diagnostic-20261123` decoded all 15 existing clips and obtained a 16-dimension VBench mean of **0.700045**. The command below reproduces the 81-frame diagnostic. [Frozen prompts and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model calcuis_wan21_t2v_q4_k_m
```
