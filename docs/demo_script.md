# FleetSignal five-minute panel demo

## Before the panel

From the project root, with dependencies installed, run:

```bash
export LLM_MODE=mock
make data && make train && make test
make app
```

Open http://localhost:8501. Use fresh demo output state for an approval walkthrough. Existing SQLite episode records will replay their saved outcomes, including approvals. In a separate terminal, `make api` starts the optional API demonstration.

For a fresh rehearsal with independent state, run `export FLEETSIGNAL_OUTPUT_DIR="$(mktemp -d)"` before `make train` and `make app`.

| Time | Do this | Expected observation |
|---|---|---|
| 0:00–0:40 | Select **Fleet Overview** and scroll to **Production planning figures**. Point to **Metric readings per day**. | 5,000 production servers, 8,640,000 daily readings and 50 simulated servers. The simulator labels six injected fault types. |
| 0:40–1:25 | Select **Anomaly Explorer**, choose **srv-014** and **CPU (%)**. Toggle the model series in the legend. | Three sets of markers on the held-out interval. Compare overlap and missed points. |
| 1:25–2:15 | Select **Incident Assistant**, keep the default alarm and click **Explain anomaly**. | A schema-validated report with severity, likely cause, suggested action and a confidence field. The runbook section shows a filename when supported by the retrieved passages. |
| 2:15–3:30 | Select **Agent Actions**, choose **CPU spike**, and click **Run scenario**. Read the trace, then click **Approve scaling**. | The graph gathers metrics and runbooks, proposes a scale-up and waits. After approval, the simulated size increases by one and the tool result shows the before and after counts. Select **False positive** and run it to see **Ignore**. |
| 3:30–4:15 | Select **Model Evaluation**. Read the holdout table and scroll to **Runbook evaluation**. | Measured P/R/F1 appear alongside reference P/R. The retrieval result and mock comparison rows appear with human ratings blank. |
| 4:15–5:00 | Select **Safety and Observability**, click **Inject malicious log line** and inspect the event table. | The app reports `prompt_injection`. Call logs show measured latency, estimated mock token use and estimated cost. |

Terminal alternative for the agent trace:

```bash
python -m agent.scenarios
curl -fsS http://127.0.0.1:8000/health
```

The CLI shows all five cases with scaling pending unless the same event has an existing approval. The health response reports the runtime mode and whether the prepared artifacts exist.
