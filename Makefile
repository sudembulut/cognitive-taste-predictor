PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup data clean-data splits features graphs train train-gnn validate etongue test lab checkpoints app

setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

data:
	$(PY) -m ctp.data.download

clean-data:
	$(PY) -m ctp.data.chemtastes

splits:
	$(PY) -m ctp.splits

features:
	$(PY) -m ctp.features.fingerprints
	$(PY) -m ctp.features.descriptors

graphs:
	$(PY) -m ctp.features.graphs

train:
	$(PY) -m ctp.models.train_classic

train-gnn:
	$(PY) -m ctp.models.train_gnn

etongue:
	$(PY) -m ctp.models.train_etongue

checkpoints:
	$(PY) -m ctp.models.train_classic
	$(PY) -m ctp.models.train_gnn

app:
	.venv/bin/streamlit run app/streamlit_app.py

validate:
	$(PY) -m ctp.models.validate_external

test:
	.venv/bin/pytest

lab:
	.venv/bin/jupyter lab
