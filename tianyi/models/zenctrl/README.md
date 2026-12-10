# ZenCtrl subject generation

[ZenCtrl](https://github.com/FotographerAI/ZenCtrl) generates a new scene from a subject image and a prompt. The launcher uses the pinned subject LoRA on the FLUX.1-schnell base from the archived A100 run. It fetches the adapter from Hugging Face and the matching base files from ModelScope.

Example input · [mug.png](mug.png)

```bash
tianyi/models/zenctrl/run.sh --image /workspace/tianyi/models/zenctrl/mug.png \
    --prompt "A studio photograph of this object on a white background" \
    --seed 42 --output outputs/zenctrl.png
```

See the [GSO-30 evaluation](../../../evaluation/zenctrl_gso30/) for the identity retrieval benchmark.
