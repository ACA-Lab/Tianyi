# CoMPaSS-FLUX.1 on MLU590

[CoMPaSS-FLUX.1](https://huggingface.co/blurgy/CoMPaSS-FLUX.1/tree/c1a3627b0282268403caf00011a2401828f514a7) is a FLUX.1-dev LoRA trained to improve the placement of objects relative to each other. The launcher downloads the pinned LoRA from Hugging Face and the BF16 base from ModelScope. Both platform entries use model CPU offload, 512 × 512 output, 20 FlowMatch Euler steps and guidance 3.5. The MLU entry computes the FP64 rotary tables on CPU and runs denoising on MLU590.

## Inference

```sh
bash tianyi/platforms/MLU_590/compass_flux_1/run.sh --prompt 'a photo of a cup to the left of a book' --seed 42 --output /outputs/compass.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model compass_flux_1
```

The archived 100-prompt GenEval scores were 0.82500 on MLU590 and 0.83125 on A100.
