# LTX-2.3 Distilled INT4 (CUDA)

M000706 indexes an MLX release. The A100 evaluation used the separately published LTX-2.3 distilled 1.1 INT4 convrot checkpoint for CUDA. [MLX release](https://huggingface.co/gajesh/LTX-2.3-mlx-q4/tree/d0dbaea606cf4edf8fb13e993fe453ba0ab90178) · [CUDA checkpoint](https://huggingface.co/Hippotes/LTX-2.3-quants/tree/a33479850859ba43185520e6b05c36dee3f38dee)

The ComfyUI workflow generates 121 frames at 960 × 544 and 24 fps with audio. It uses eight Euler ancestral CFG++ steps, the LTX scheduler, CFG 1 and tiled VAE decoding. [Workflow](workflow.json)

```bash
bash tianyi/models/ltx23_mlx_q4_cuda/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_int4.mp4
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_mlx_q4_cuda
```

Run `M000706-t2v-01` scored **0.588605** across 16 VBench dimensions on 15 prompts. VBench scores the video stream. [Evaluation](../../../evaluation/vbench_t2v/README.md)
