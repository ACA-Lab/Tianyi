# InstructIR

The original FP32 InstructIR restoration network takes the source at native resolution. Its BGE micro text encoder runs on the CPU with normalized mean pooling. The instruction head and the image network run on one A100. The architecture sizes and seven-way head come from the authors' `eval5d.yml`. ImgEdit50 supplies each original RGB photograph, instruction and seed. [Author source and configuration](https://github.com/mv-lab/InstructIR/tree/3c0299ff6dc32cdd218ec02abbb92febab6fcfb2) · [Image and language-head checkpoints](https://huggingface.co/marcosv/InstructIR/tree/faa7dcfaa04721d7e0e52d4dbef2abb5f5b5d07a) · [Text encoder](https://huggingface.co/TaylorAI/bge-micro-v2/tree/3edf6d7de0faa426b09780416fe61009f26ae589)

Example input · [bench-noisy.png](bench-noisy.png)

```sh
bash tianyi/models/instructir/run.sh \
  --image /workspace/tianyi/models/instructir/bench-noisy.png \
  --prompt 'Remove the noise and keep the details of the bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model instructir
```

Archived run `M001239-edit-09` scored 50 images against their edit instructions. Its ImgEdit Judge mean was **2.17/5 (0.434)**. Fourteen responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
