# SigLIP SO400M/14 384 on MLU590

SigLIP gives a similarity score for each image and candidate text. The runner uses the [384-pixel checkpoint](https://huggingface.co/google/siglip-so400m-patch14-384/tree/9fdffc58afc957d1a03a25b10dba0329ab15c2a3) in FP16 with the released image processor.

```sh
bash tianyi/platforms/MLU_590/siglip_so400m_384/run.sh --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

```sh
python3 evaluation/inaturalist_text/evaluate_MLU590.py --model siglip_so400m_384
```

The evaluation uses 100 iNaturalist photos and scientific names and reports Recall@1 and Recall@5 in both directions. [Dataset and scoring](../../../../evaluation/inaturalist_text/README.md)
