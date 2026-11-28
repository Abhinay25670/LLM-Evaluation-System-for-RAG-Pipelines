# LLM Evaluation System

Evaluate a retrieval-augmented generation (RAG) pipeline on 20 questions about a penguin PDF. Generate answers with LangChain and OpenAI, score them with DeepEval, and compare saved runs in Streamlit.

![Streamlit dashboard screenshot from the saved evaluation comparison](screenshots/Screenshot_1.png)

## Quick start

Install Python 3.12 or later and `uv`, then run these commands from the project root.

```sh
uv sync --locked
uv run streamlit run dashboard.py
```

The dashboard loads three bundled evaluation summaries and works without an API key. It shows per-run averages, a comparison chart, a run inspector, and the highest-scoring run for each metric.

## How the evaluation works

1. PyMuPDF extracts text blocks from [the source PDF](pdfs/Penguins_ACL.pdf). OpenAI's `text-embedding-3-large` embeds the blocks in a LangChain in-memory vector store.
2. A LangChain agent uses `gpt-4o` and a similarity-search tool to answer each question in [the evaluation dataset](eval_dataset.jsonl). The runner saves the generated answer, expected answer, and the context returned by the agent.
3. DeepEval scores each case. The summary script prints the mean and pass rate for each metric using a passing threshold of 0.7.

| Metric | What it measures |
| --- | --- |
| Answer relevancy | How directly the answer addresses the question |
| Faithfulness | Whether the supplied context supports the answer |
| Context relevancy | How useful the supplied context is for answering the question |
| Correctness | How factually accurate the answer is compared with the expected answer |

## Run a fresh evaluation

Create a root-level `.env` from [.env.example](.env.example) and set `OPENAI_API_KEY`. Run the following from the project root. Embedding, answer generation, and scoring can incur API charges.

```sh
uv run --env-file .env python -m versions.v3.eval_runner3
uv run --env-file .env python -m versions.v3.eval_all_metrics3_fast
uv run python -m versions.v3.evaluation_summary3
```

These commands write `results3.jsonl` and `evaluated_results3.jsonl` to the project root. The dashboard reads separate summary files, so it continues to show the bundled results after a fresh run. The three version directories use the same RAG pipeline.

To print the summary for the bundled v3 results without making API calls, run the summary script from its version directory.

```sh
cd versions/v3
uv run python evaluation_summary3.py
cd ../..
```

## Saved results

Each row shows the mean scores for 20 test cases from the summaries used by the dashboard.

| Saved run | Answer relevancy | Faithfulness | Context relevancy | Correctness |
| --- | ---: | ---: | ---: | ---: |
| `experiment_v1_k3` | 0.988 | 1.000 | 0.733 | 0.900 |
| `experiment_v2_k1` | 1.000 | 1.000 | 0.781 | 0.915 |
| `experiment_v3_k2` | 1.000 | 1.000 | 0.787 | 0.890 |

All three summary files store a retriever `k` of 3, while the active retrieval tool uses `k=2`. The stored metadata and run labels are inconsistent for v2 and v3, so these scores cannot establish the effect of changing `k`. Scores can vary between runs because the metrics use LLM judges.

## Dashboard screenshots

![Dashboard table of the three saved evaluation runs](screenshots/Screenshot_1.png)

![Metric comparison chart for the three saved runs](screenshots/Screenshot_4.png)

![Run inspector showing retriever k, test count, and metric scores](screenshots/Screenshot_2.png)

![Best score by metric table](screenshots/Screenshot_3.png)

## Project layout

| Path | Purpose |
| --- | --- |
| [`RAG1/`](RAG1/) | PDF extraction, vector indexing, retrieval, and answer generation |
| [`eval_dataset.jsonl`](eval_dataset.jsonl) | Questions and expected answers |
| [`versions/`](versions/) | Evaluation scripts and bundled per-case results |
| [`single_tests/`](single_tests/) | Standalone DeepEval metric examples |
| [`dashboard.py`](dashboard.py) | Streamlit dashboard for the three root-level `experiment_v*.jsonl` summaries |
