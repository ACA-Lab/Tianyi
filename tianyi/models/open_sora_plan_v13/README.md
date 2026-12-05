# Open-Sora-Plan v1.3.0

```sh
tianyi/models/open_sora_plan_v13/run.sh --prompt "A person swimming in the ocean." --output /outputs/open-sora-plan.mp4
python3 -m evaluation.vbench_t2v.evaluate --model open_sora_plan_v13
```

The archived A100 run used the v1.3.1 author code, the v1.3.0 diffusion checkpoint, WFVAE and mT5-XXL. It generated 33 frames at 640 × 352 and 18 fps with FP16 weights, 30 Euler ancestral steps and guidance scale 7.5. [Author code](https://github.com/PKU-YuanGroup/Open-Sora-Plan/tree/c41050ae06ef35dd9da531d29431dbea6e53a9d9) · [Model](https://huggingface.co/LanguageBind/Open-Sora-Plan-v1.3.0/tree/cd3b49a3500b98724bd01eb00bdae59f1c247750) · [mT5-XXL](https://huggingface.co/google/mt5-xxl/tree/e07c395916dfbc315d4e5e48b4a54a1e8821b5c0)

The 15 frozen VBench prompts were passed verbatim. One clip per prompt scored **0.6420302249300697** across 16 dimensions. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
