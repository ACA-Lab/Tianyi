# Proteus v0.4 on MetaX C500

Proteus v0.4 is an SDXL text-to-image checkpoint. C500 uses the same FP16 weights and sampling settings as A100, with 1024 × 1024 images, 20 KDPM2 ancestral steps, and guidance 4. The C500 adapter uses the A100 Philox indexing for the initial latent and the scheduler noise. The runner downloads the pinned weights on first use. [Proteus v0.4 weights](https://huggingface.co/dataautogpt3/ProteusV0.4/tree/0dfa4101db540e7a4b2b6ba6f87d8d7219e84513)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/proteus_v0_4/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/proteus.png
```

## Evaluation

C500 and A100 both scored **0.850** on the 100-prompt GenEval run. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_4
```
