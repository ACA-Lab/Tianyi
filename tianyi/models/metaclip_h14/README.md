# MetaCLIP H/14

MetaCLIP uses FP16 weights on one A100 and batches of 16 images. The reported recall averages over tied ranks. Stable fixture order gives 0.55 on this cohort. Image-to-text Recall@1 on 100 flowering-plant photos was **0.555**. [Checkpoint](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b/tree/ff60fc0029c2f7f7010c9a5b4869163e79903c08) · [Dataset and evaluation](../../../evaluation/inaturalist_text/README.md)

Example input · [orchid.jpg](orchid.jpg)

```sh
bash tianyi/models/metaclip_h14/run.sh --image /workspace/tianyi/models/metaclip_h14/orchid.jpg --text 'a wooden bench' 'a pine tree'
python3 evaluation/inaturalist_text/evaluate.py --model metaclip_h14
```
