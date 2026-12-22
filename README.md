# Accumulated conversational context and LLM hate speech detection in Brazilian Portuguese

Code, data and model outputs for the paper *"From Scratch to the Limit: A Comparative Analysis of the Effect of Accumulated Conversational Context on Hate Speech Detection by Large Language Models in Brazilian Portuguese"* (under review).

Five open-weight LLMs labeled the same 11,246 Brazilian Portuguese texts (5,623 hate, 5,623 non-hate) in two conditions:

- **fresh** (`novo` in the code): every text is sent in a new conversation with an empty history;
- **accumulated** (`acumulado`): texts are sent one per message in the same conversation, which keeps its history until it reaches 30,000 tokens; a new conversation then starts.

Everything else (prompt, decoding, quantization, order of the texts) is the same in both conditions.

## What is here

```
data/
  corpus.csv            the 11,246 texts of the experiment (id, ordem, texto, label, origem, text_sha256, text_released)
  unified_dataset.csv   the 47,762-row unified dataset the corpus was sampled from (same columns, without ordem)
  restore_texts.py      fills in withheld texts from copies of the original datasets, by hash
prompts/
  prompt_odio_amplo.txt the classification prompt used in every run (Appendix A of the paper)
modelos.json            model checkpoints, llama-server options and decoding settings
amostrar.py             draws the balanced sample from the unified dataset
estimar_tokens.py       estimates how many texts fit in one accumulated conversation
rodar_experimento.py    runs one model in one condition against an OpenAI-compatible endpoint
cluster/                Slurm scripts used to build llama.cpp, download the models and run them on one GPU
results/
  predictions/          one JSONL per model and condition (112,460 records) and the run metadata
  tables/               every table and statistic in the paper, produced by analysis/reproduce_paper.py
  figures/              Figs. 2-4, produced by analysis/figures.py
analysis/
  reproduce_paper.py    recomputes all tables and statistics from results/predictions
  figures.py            draws Figs. 2-4 from results/tables
```

Code comments, variable names and some column names are in Portuguese: `novo` = fresh, `acumulado` = accumulated, `texto` = text, `origem` = source, `ordem` = presentation order, `chat_idx` = conversation index, `posicao_no_chat` = position in the conversation, `pred` = predicted label (1 = hate, 0 = not hate, empty = unparseable answer).

## Reproducing the paper's numbers

Requires Python 3.10+ and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
python analysis/reproduce_paper.py                  # about one minute; writes results/tables/
python analysis/figures.py results/tables results/figures
```

All resampling uses fixed seeds in a fixed order, so the confidence intervals and p-values match the paper to the last digit:

| Paper | File |
|---|---|
| Table 3 (metrics per model and condition) | `table3_metrics.csv` |
| ΔF1 and ΔMCC with 95% CIs over conversations, permutation p-values with Holm correction (RQ1, Fig. 2) | `delta_f1.csv` |
| Logistic regressions with SEs clustered by conversation: correctness, "hate" propensity and anchoring (RQ2, RQ3) | `regressions.csv` |
| F1 and share predicted as hate by position bin, with conversation bootstrap CIs (Figs. 3-4) | `3_por_posicao.csv` |
| Precision and F1 at 12% and 5% prevalence | `prevalence.csv` |
| TuPyE vs. other sources | `by_source.csv` |
| gpt-oss tokens per answer by position | `gptoss_tokens_by_position.csv` |

Statistical details: the unit of resampling is the conversation of the accumulated condition (73-84 per model); each text keeps the conversation it had there in both conditions. The bootstrap draws 2,000 conversation resamples; the permutation test swaps the two conditions within whole conversations 10,000 times. gpt-oss-20b gave 4 unparseable answers (1 fresh, 3 accumulated); those texts are dropped from that model's paired comparisons.

## Re-running the experiment

The runs in the paper (November 2026) used llama.cpp's `llama-server` on one NVIDIA RTX 4090 (24 GB), with the GGUF checkpoints listed in `modelos.json` (Q4_K_M quantization; MXFP4 for gpt-oss-20b), a 32,768-token context, 8-bit KV cache, temperature 0 and seed 42. Thinking is disabled where the chat template allows it, and gpt-oss-20b uses `reasoning_effort=low`.

1. Restore the full texts (see *Data* below): `python data/restore_texts.py SOURCE.csv ... --out data/corpus_full.csv`.
2. On a Slurm cluster with a GPU node, from the repository root (set the `--partition` line in the `.sbatch` files to your cluster's GPU partition):
   ```bash
   bash cluster/00_preparar.sh                 # Python env + llama.cpp source (login node)
   sbatch cluster/02_compilar_llamacpp.sbatch  # build llama-server with CUDA (sm_89)
   bash cluster/03_baixar_modelos.sh           # download the GGUF files (~65 GB)
   AMOSTRA=data/corpus_full.csv bash cluster/rodar_todos.sh
   ```
   `cluster/01_diagnostico.sbatch` reports what a GPU node offers if the build fails. Interrupted runs resume where they stopped.
3. Without Slurm, start `llama-server` yourself with the options from `modelos.json` (`_comum.args_servidor` plus the model's own), set `BASE_URL_LOCAL=http://127.0.0.1:PORT/v1`, and run
   ```bash
   python rodar_experimento.py --modelo llama8b --condicao novo      --amostra data/corpus_full.csv
   python rodar_experimento.py --modelo llama8b --condicao acumulado --amostra data/corpus_full.csv
   ```

Outputs go to `resultados/<model>_<condition>.jsonl`. Greedy decoding on a GPU is not guaranteed to be bit-identical across llama.cpp versions, drivers or hardware, so a re-run may differ from the released predictions in a small number of answers.

To rebuild the sample from the unified dataset: `python amostrar.py data/unified_dataset.csv --n 11246 --prop-odio 0.5 --seed 42 --saida corpus_rebuilt.csv` (ids are row numbers of the unified dataset; this reproduces `corpus.csv` exactly once the texts are restored).

## Data

The corpus combines TuPyE and four smaller Portuguese sources (Table 1 of the paper). Texts are released only where the source's license allows redistribution:

- **TuPyE** rows (`origem` starting with `tupye_`, 9,995 of the 11,246 texts) include the text. TuPyE is distributed under CC BY 4.0; see `DATA_LICENSES.md` for attribution.
- **Other** rows (`comentarios_toxicos`, `multilingue`, `cyberbully`, `fortuna_original`, 1,251 texts) keep their id, label, source, order and the SHA-256 of the text, but the text itself is withheld (`text_released = 0`). `data/restore_texts.py` restores them from copies of the original datasets.

In the released predictions, gpt-oss-20b's reasoning traces (`raciocinio`) are removed for the withheld rows, because they often quote the input text (`raciocinio_omitido = true`). Every other field is as recorded.

Run metadata (`*_meta.json`) keeps the prompt, the model configuration and the start time of each run; cluster job and node identifiers were removed.

The texts are social media comments, many of them offensive. They are released for research on hate speech detection only.

## License

Code: MIT (see `LICENSE`). Data: the license of each original dataset (see `DATA_LICENSES.md`). Model outputs in `results/`: CC BY 4.0.

## Citation

If you use this repository, please cite the paper (reference to be added after review).
