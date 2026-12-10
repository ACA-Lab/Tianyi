# SigLIP SO400M/14 384

The slow/fast processor selection follows the released AutoProcessor. One A100 runs eight images per batch in FP16 with maximum-length text padding and scores all 100 scientific names. Image-to-text Recall@1 on 100 flowering-plant photos was **0.51**. [Checkpoint](https://huggingface.co/google/siglip-so400m-patch14-384/tree/9fdffc58afc957d1a03a25b10dba0329ab15c2a3) · [Dataset and evaluation](../../../evaluation/inaturalist_text/README.md)

Example input · [orchid.jpg](orchid.jpg)

```sh
bash tianyi/models/siglip_so400m_384/run.sh --image /workspace/tianyi/models/siglip_so400m_384/orchid.jpg --text 'a wooden bench' 'a pine tree'
python3 evaluation/inaturalist_text/evaluate.py --model siglip_so400m_384
```
