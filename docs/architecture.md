# Architecture and course mapping

```mermaid
flowchart LR
    sim["Telemetry simulator"] --> metrics["Metrics Parquet"]
    metrics --> detect["Causal feature builder and three detectors"]
    detect --> evaluation["Holdout predictions and reports"]
    detect --> event["Canonical anomaly event"]
    runbooks["Runbooks and incident postmortems"] --> ingest["Fixed or heading-based chunks"]
    ingest --> index["MiniLM embeddings in Chroma"]
    index --> retriever["Cosine retrieval, MMR or reranking"]
    event --> triage["Triage and incident summary"]
    retriever --> answer["Grounded assistant"]
    triage --> context["Gather metrics and runbook context"]
    metrics --> context
    retriever --> context
    context --> decide["Choose ignore, alert, ticket or scale"]
    decide --> policy["Guardrails and approval"]
    policy --> act["Simulated alert, ticket or scaling"]
    policy --> report["Operational trace"]
    act --> report
    report --> memory["SQLite episode log"]
    memory --> decide
    triage --> llm["Groq or deterministic mock"]
    answer --> llm
    decide --> llm
    llm --> audit["Call metrics and guardrail events"]
    evaluation --> ui["Streamlit and FastAPI"]
    report --> ui
    answer --> ui
    audit --> ui
```

The detector emits raw metrics, signed training-relative deviations and up to twelve readings. The scoring endpoint uses the same causal feature transform as the holdout evaluation. Each server has a separate fitted mean and dispersion. The autoencoder gives overlapping rolling summaries one quarter of their original scale so the current measurement has more influence on reconstruction error. Decision thresholds use the chronological calibration slice.

| Course unit | Modules | Concept demonstrated |
|---|---|---|
| Foundations | `config`, `data.generate_data`, `detection` | Fleet arithmetic, seasonality, feature engineering and holdout evaluation |
| Prompt Engineering and API Integration | `llm.client`, `llm.prompts`, `llm.summarizer`, `llm.robustness_study` | Few-shot examples, bounded JSON, retries and sampling controls |
| RAG | `rag.ingest`, `rag.retriever`, `rag.assistant`, `rag.evaluate_rag` | Chunking, embeddings, vector search, citations and human evaluation |
| Agentic AI | `agent.graph`, `agent.tools`, `agent.scenarios` | Typed tools, short-term server memory, persistent episodes and a human decision gate |
| Deployment and Responsible AI | `api.main`, `app.streamlit_app`, `safety` | Service boundaries, validation, local action controls, logs and metrics |
