PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export MPLBACKEND := Agg
export TOKENIZERS_PARALLELISM := false
export ANONYMIZED_TELEMETRY := false

.PHONY: data train test app api
data:
	$(PYTHON) config.py
	$(PYTHON) -m data.generate_data

train:
	$(PYTHON) -m detection.evaluate
	$(PYTHON) -m rag.ingest
	$(PYTHON) -m rag.evaluate_rag
	$(PYTHON) -m llm.robustness_study

test:
	LLM_MODE=mock HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PYTHON) -m pytest -q

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

api:
	$(PYTHON) -m uvicorn api.main:app --host 127.0.0.1 --port 8000
