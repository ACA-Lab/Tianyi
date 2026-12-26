# Krea 2 Realism V2 on MLU590

Realism V2 is a full-factor LoKr adapter for Krea 2 Turbo. The loader merges it at strength 1.5 into 256 transformer weights on CPU. One MLU590 holds the BF16 pipeline throughout generation. It uses the same 512 × 512 images, eight FlowMatch Euler steps and guidance 0 as A100. The Diffusers checkpoint downloads from a Hugging Face mirror whose inference files match the original release. [Adapter](https://huggingface.co/RudySen/Krea2-realism-V2/tree/ad6f07e426303e7087d215362dbc057b0073dca3) · [Base mirror](https://huggingface.co/pinecoresystems/Krea-2-Turbo/tree/96c087e6055513f778d2242ce6dbf97d6ac5dde2)

## Inference

```sh
bash tianyi/platforms/MLU_590/krea_2_realism_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_realism_v2/bench.png
```

## Evaluation

GenEval generates the shared 100 prompts on MLU590 and scores the images on CPU. The CPU generator uses seeds 42–141. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_realism_v2
```
