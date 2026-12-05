# Wan 2.2 ScatMaster V2 T2V

```sh
tianyi/models/wan22_scat_t2v/run.sh --prompt "a person swimming in ocean" --output /outputs/swimming.mp4
python3 -m evaluation.vbench_t2v.evaluate --model wan22_scat_t2v
```

The A100 run used the two ScatMaster V2 LoRAs at strength 1.0 with BF16 and model CPU offload. It generated 81 frames at 832 × 480 and 16 fps using eight UniPC steps, flow shift 4, guidance 5 and a seeded CPU generator. [Base checkpoint](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7) · [Adapters](https://huggingface.co/obsxrver/wan2.2-t2v-scat/tree/924e0edc3cc8e1c55ae3151189c95e002b3c5726)

The reconciled run `M001439-b1-vbench15-20261114` scored **0.6925185514509272** across 16 VBench dimensions. The archive contains one decoded video for each of the 15 frozen prompts. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
