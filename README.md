# FleetSignal

An offline-ready B.Tech CSE demonstration of anomaly detection, Groq prompt engineering, retrieval-augmented generation and an approval-gated LangGraph agent. The production planning case covers 5,000 servers and 200 customers. The classroom dataset contains 50 simulated servers over 30 days.

```mermaid
flowchart LR
    sim["Five-minute telemetry simulator"] --> data["Parquet"]
    data --> detectors["Thresholds, Isolation Forest, Autoencoder"]
    detectors --> event["Scored anomaly event"]
    event --> report["Groq or offline incident summary"]
    event --> agent["LangGraph monitoring agent"]
    runbooks["Markdown runbooks"] --> chroma["MiniLM and Chroma"]
    chroma --> rag["Grounded runbook assistant"]
    rag --> console["Streamlit and FastAPI"]
    report --> console
    chroma --> agent
    agent --> approval["Policy and human approval"]
    approval --> actions["Simulated actions and episode log"]
    actions --> console
```

## Set up and run

Use Python 3.10 or later with compatible wheels for your OS. Python 3.12 is the verified demo runtime. Package installation needs a package index or a prepared local wheelhouse. Both the mock LLM and the bundled retrieval model run offline after installation.

```bash
cd fleetsignal
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
export LLM_MODE=mock
make data && make train && make test
make app
```

| Command | Purpose |
|---|---|
| `make data` | Recalculate fleet totals and write synthetic telemetry |
| `make train` | Train and evaluate all detectors, index runbooks and generate RAG and robustness CSVs |
| `make test` | Run deterministic offline pytest checks |
| `make app` | Run the six-tab dashboard at http://localhost:8501 |
| `make api` | Run FastAPI at http://127.0.0.1:8000 with Swagger at `/docs` |

Set `FLEETSIGNAL_DATA_PATH` or `FLEETSIGNAL_OUTPUT_DIR` in your shell to override the default data file or output directory.

Leave the key blank for automatic mock mode, or export `LLM_MODE=mock` to force it. For live Groq, unset the mock override, set `LLM_MODE=auto` and `GROQ_API_KEY` in `.env`, and restart the app. `GROQ_MODEL` defaults to `openai/gpt-oss-20b`. Use `INPUT_PRICE_PER_MILLION` and `OUTPUT_PRICE_PER_MILLION` to configure estimated USD cost. The implementation uses the [official Groq Python SDK](https://console.groq.com/docs/quickstart).

## Demo and artifacts

Open Fleet Overview, inspect detector markers in Anomaly Explorer, and click **Explain anomaly** in Incident Assistant. Run the CPU spike from Agent Actions, then click **Approve scaling** to add a simulated instance. The agent persists the proposal and deduplicates action replays. Open Safety and Observability and click **Inject malicious log line**. Find exact timings and clicks in [the five-minute demo script](docs/demo_script.md).

- Detection precision, recall and F1 come from the final 30% of timestamps. The earlier 70% contains a fitting partition and a chronological calibration partition. The reference benchmark is supplied by the assignment.
- `outputs/detection_comparison.md`, `confusion_matrices.json`, and three PNGs show the holdout outcomes. `outputs/robustness.csv` reports the eight fixed-task configurations.
- `outputs/rag_evaluation.csv` has paired RAG and LLM-only answers, measured latency and expected-source retrieval hits. Fill `manual_correctness` and `manual_faithfulness` with integer scores from 1 to 5, then run `python -m rag.evaluate_rag --ratings outputs/rag_evaluation.csv`. Use 1 for incorrect/unsupported, 3 for partial and 5 for correct/fully supported by the reference or cited text.
- Use `python -m rag.ingest --strategy semantic` for header chunks, or `python -m rag.ingest` to restore fixed windows. The retriever also supports MMR and a separately supplied local cross-encoder via `rerank_model`.
- `python -m agent.scenarios` prints operational traces for all five scenarios. The graph saves episodes in SQLite. Local files record alerts, tickets and simulated fleet size.
- Architecture and course mappings are in [architecture.md](docs/architecture.md). Fleet calculations and production rollout are in [calculations.md](docs/calculations.md) and [proposal.md](docs/proposal.md).

## Screenshots

Add panel screenshots of Fleet Overview, the approval step and the injection demo here.

## Limitations

Synthetic detection scores describe the simulator and its labels. Tiny configurable fleets can have sparse fault types and produce different rankings. RAG hit-rate measures retrieved filenames. Mock text and latency characterize the local demo, and model response quality requires human review. The separate live API needs a valid key and internet access. The local app uses shared demo state and a caller-supplied API approval flag. A production service requires authenticated identities, tenant authorization, reviewable approval records, monitoring and data retention controls. The deployment proposal describes forecasting as a future rollout phase.
