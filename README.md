# BiFocalRAG: Triples Point Backwards

Code for the study *BiFocalRAG: Triples Point Backwards — Bridge State Governs Triple-Augmented Cross-Encoder Reranking in Graph-Based Multi-Hop RAG* (Nguyen Duc Anh, UET-VNU; draft).

This repository is built on [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) by the OSU NLP Group (MIT License). The first commit is an unmodified snapshot of HippoRAG at `d5c8329`; every later commit is ours. The original README is kept as [`README_HippoRAG.md`](README_HippoRAG.md), and the license in [`LICENSE`](LICENSE) is unchanged. If you use the HippoRAG 2 pipeline itself, please cite the HippoRAG 2 paper.

> **Naming note.** Scripts and logs in `reproduce/` still use the earlier working name **BridgeLook**. BridgeLook(-2) and BiFocalRAG are the same system.

## What this is about

Graph-based RAG systems increasingly append knowledge-graph **triples** to the input of a cross-encoder reranker. A multi-hop query exists in two states:

- **original**: the bridge entity is not in the query ("Who is the mother of the father of Julia Murdock Smith?"), and a triple supplies the missing link;
- **filled**: a decomposition step has put the bridge in the query ("Joseph Smith » mother"), but the triple still describes the first hop.

We find that the same triples **help in the original state and hurt in the filled state**, and we build a two-branch pipeline that gives triples only to the original-query branch.

| Measurement (MuSiQue, `bge-reranker-v2-m3`, hit@1 of the next-hop gold passage) | dev | held-out test |
|---|---|---|
| triples, original query | +8.1 | – |
| triples, filled sub-question | −27.1 | – |
| interaction (filled − original) | −35.2 | −31.0 (99% CI −35.8 to −26.6) |

The interaction is negative for all five rerankers tested (four model families) on dev and test, and again on 2WikiMultiHopQA. Interventions show the reranker follows the hop that the triples describe; random text of the same length does not hurt, so the harm comes from content, not length.

**BiFocalRAG** (two LLM calls per question; the bridge branch uses no LLM):

1. LLM call 1 filters the retrieved triples (at most 3) and writes a sub-question skeleton with `#k` placeholders.
2. **Branch A** (original query, with triples): PPR top-20 passages, cross-encoder reads the question plus up to 3 triples that share an entity with the passage, fused with the PPR rank by RRF.
3. **Bridge branch** (filled sub-question, no triples): fill the previous bridge into the sub-question, rank candidates with the cross-encoder, read the next bridge with an extractive span reader (`deberta-v3-large-squad2`), repeat per hop.
4. Merge: keep the top 3 of branch A, fuse the rest with RRF. LLM call 2 reads the top 5 passages.

Recall@5 on the test sets (DeepSeek reader), branch A → BiFocalRAG:

| | MuSiQue | 2WikiMultiHopQA | HotpotQA |
|---|---|---|---|
| HippoRAG 2 | 66.8 | 92.2 | 92.4 |
| branch A | 72.8 | 93.3 | 96.4 |
| BiFocalRAG | **75.2** | **94.7** | 97.0 |
| A → BiFocalRAG | +2.4* | +1.4* | +0.6 (n.s.) |

\* significant after Holm correction.

### Limitations (please read)

- **EM and F1 do not improve significantly** (none of 12 comparisons survives Holm). The gain is in retrieval only.
- No comparison with external graph-RAG systems yet.
- The MuSiQue test set was used to evaluate the pipeline before the mechanism was confirmed; the held-out confirmation uses the gold bridge.
- 2WikiMultiHopQA sub-questions are template-built (near ceiling); HotpotQA has no sub-questions, so the mechanism study was not run there.
- All rerankers are zero-shot. Absolute numbers are not comparable with the HippoRAG 2 paper (different embedding model and reader).

## Layout

| Path | Contents |
|---|---|
| `reproduce/bridgelook.py` | End-to-end pipeline: steps `d1a` (LLM call 1), `d1b` (Recall@5), `read` (EM/F1), `abl` (ablations) |
| `reproduce/bridgelook_extra.py` | Mechanism experiments (`p0y`, `p0z`, `p0w`, `confirm`, ...), `--dataset musique\|2wikimultihopqa`, `--part dev\|test`; reranker chosen with `BL_CE` |
| `reproduce/skelbind.py` | Model loading and the shared hop/candidate utilities (includes monoT5 scoring) |
| `reproduce/analyze_runs.py`, `bridgelook_stats.py` | Paired bootstrap (two-sided), Holm correction, cluster-bootstrap CIs |
| `reproduce/run_*.sh` | Runners for the panel of rerankers, the gates, and the test runs |
| `reproduce/q1_audit/` | Extra analysis scripts and figure code |
| `reproduce/dataset/` | MuSiQue, 2WikiMultiHopQA, HotpotQA (dev/test splits) |
| `src/hipporag/`, `main.py` | HippoRAG 2 with the changes listed in the commit history |
| `tests/` | Tests, including regression tests for the statistics |

## Setup

```bash
uv venv --python 3.10 .venv
uv pip install -e .
cp .env.example .env     # fill in API keys; never commit .env
set -a; source .env; set +a
```

Hugging Face models used (downloaded on first run): `BAAI/bge-reranker-v2-m3` (and four other rerankers for the panel), `BAAI/bge-m3`, `deepset/deberta-v3-large-squad2`. A single small GPU is enough (we used a 4 GB RTX 3050 Ti, one heavy process at a time).

## Running

Build the HippoRAG index first (`main.py --index_only true ...`; see `README_HippoRAG.md` and `python main.py --help`), then run the steps in order. [`reproduce/run_bridgelook_test.sh`](reproduce/run_bridgelook_test.sh) shows the full sequence we used:

```bash
.venv/bin/python reproduce/bridgelook.py d1a --dataset musique --part test   # LLM call 1 (paid)
.venv/bin/python reproduce/bridgelook.py d1b --dataset musique --part test   # Recall@5
.venv/bin/python reproduce/bridgelook.py read --dataset musique --part test  # EM/F1 (paid)
```

Mechanism experiments, for example the five-reranker panel:

```bash
bash reproduce/run_panel.sh bgelarge=BAAI/bge-reranker-large   # DS=2wikimultihopqa PART=all for 2Wiki
```

The run scripts read the LLM gateway and model names from `.env` and the script headers; adjust them to your provider. The frozen evaluation configuration (parameters fixed before the test run) is listed in the paper's parameter table.

## Status

Research draft; the paper is not yet published. Results above are from our own runs and have not been independently reproduced. Some run scripts hard-code our LLM gateway URL and model names.

## License

MIT, inherited from HippoRAG (see `LICENSE`). Copyright of the upstream code belongs to the OSU NLP Group.
