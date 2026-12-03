# Krea Realtime Video

Krea’s causal Wan transformer generates nine consecutive blocks. The text encoder runs in BF16, the VAE in FP16 and the transformer moves between CPU and GPU in groups of four layers. [Krea modular pipeline](https://huggingface.co/krea/krea-realtime-video/tree/6b5d204f9d14c3c3a59608e49d1da7fad90daf8d) · [Wan conditioning components](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers/tree/38ec498cb3208fb688890f8cc7e94ede2cbd7f68)

```sh
bash tianyi/models/krea_realtime_video/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/krea_realtime_video/sample.mp4
```

Run `M001037-t2v-13` produced 105 frames per prompt at 832 × 480 and 24 fps on one A100. Each block used six denoising steps and continued the same CPU generator. All 15 frozen prompts produced decodable videos, with seeds 42–56. The mean over the 16 VBench dimensions was **0.736755**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model krea_realtime_video
```
