# Data sources and licenses

`data/corpus.csv` and `data/unified_dataset.csv` combine the datasets below. The `origem` column says where each text comes from.

| `origem` | Dataset | Text released here | License |
|---|---|---|---|
| `tupye_leite`, `tupye_vargas`, `tupye_fortuna`, `tupye_oliveira` | TuPyE (Oliveira, Reis & Ebecken, 2023), which aggregates ToLD-Br (Leite et al., 2020), HateBR (Vargas et al., 2022), the dataset of Fortuna et al. (2019) and texts annotated by the TuPyE authors. https://huggingface.co/datasets/Silly-Machine/TuPyE-Dataset | yes | CC BY 4.0 |
| `fortuna_original` | Fortuna et al. (2019), *A Hierarchically-Labeled Portuguese Hate Speech Dataset*, ALW 2019 | no (hash only) | see the original release |
| `multilingue` | Moosa & Najiba, *Multi-lingual HateSpeech Dataset*, Kaggle, DOI 10.34740/KAGGLE/DS/2260058 (Portuguese portion) | no (hash only) | see the dataset page |
| `cyberbully` | Bhowmick & Barman, *Multi-Lingual Semantic Cyberbully Detection*, Kaggle, DOI 10.34740/KAGGLE/DS/7576976 (Portuguese portion) | no (hash only) | see the dataset page |
| `comentarios_toxicos` | *Comentários Tóxicos PT-BR*, Kaggle, https://www.kaggle.com/datasets/gedorneto/comentrios-toxicos-ptbr | no (hash only) | see the dataset page |

Labels in this repository are binary (1 = hate speech, 0 = not hate speech), as used in the paper.

**Attribution for TuPyE (CC BY 4.0).** The TuPyE texts are redistributed unchanged except for selection into this corpus. Please cite:

> F. Oliveira, V. Reis, N. Ebecken. TuPy-E: detecting hate speech in Brazilian Portuguese social media with a novel dataset and comprehensive analysis of models. arXiv:2312.17704, 2023.

and the original datasets that TuPyE aggregates (ToLD-Br, HateBR and Fortuna et al., 2019).

**Withheld texts.** For the other sources, each row keeps its id, label, source and the SHA-256 of its exact UTF-8 text. `data/restore_texts.py` restores the texts from copies of the original datasets obtained from their own pages.
