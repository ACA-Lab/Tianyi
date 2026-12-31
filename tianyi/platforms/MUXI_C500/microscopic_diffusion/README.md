# Microscopic Diffusion on MetaX C500

[Microscopic Diffusion](https://huggingface.co/Fictiverse/Stable_Diffusion_Microscopic_model)
generates images in the style of microscope photographs. The runner adds
the author's trigger word `Microscopic` to each prompt. Supply the subject
without the trigger word. The launcher enables deterministic MCDNN
convolutions in the C500 container before loading the model.

## Inference

The FP16 text encoder uses the [PhotoMaker math tables](../photomaker_v2/README.md#inference).
If you already have `photomaker.npz`, reuse it. Otherwise, run this once
on an A100 and copy `outputs/photomaker.npz` to `outputs/` on the C500 host.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.photomaker_v2.capture
```

[Build the shared image and select a C500](../README.md#setup). The first
run downloads the checkpoint from Hugging Face. The runner uses the
[A100 settings](../../../models/microscopic_diffusion/config.json) for
512 × 512 images, FP16 weights, 50 PNDM steps and guidance 7.5.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/microscopic_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

For the same input on A100, use `--prompt 'Microscopic a photo of a bench'`
with the [A100 runner](../../../models/microscopic_diffusion/README.md).

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates images for the
first 100 prompts with CPU seeds 42–141. The CPU detector scores the objects
in the original prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model microscopic_diffusion
```

### Replaying the M000658 C500 repair

For the 100-request batch from `repair-20261231-det658`, follow the
[offline replay instructions](replay/README.md). This entry pins the FP16
runtime, checks the A100 call trace and runs the original GenEval CPU
detector. The controller patch is applied in a separate workspace.
