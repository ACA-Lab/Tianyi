# NetaYume v3.5 on MetaX C500

[NetaYume v3.5 Pretrained](https://huggingface.co/duongve/NetaYume-Lumina-Image-2.0)
generates anime illustrations from text. The all-in-one checkpoint includes
the diffusion model, text encoder and VAE.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. ComfyUI 0.37 runs the
[A100 workflow](../../../models/netayume_v35/workflow.json) with BF16 sampling.
The runner downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/netayume_v35/run.sh \
  --prompt "A blue-haired girl under a cherry tree" --seed 42 \
  --output /outputs/cherry.png
```

The workflow generates a 1024 × 1024 PNG in 40 steps with `res_multistep`,
the `linear_quadratic` schedule, CFG 5 and shift 6.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. Mean category accuracy was 0.80625 on C500 and 0.83125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model netayume_v35
```
