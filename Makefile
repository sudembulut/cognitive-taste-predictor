PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup data clean-data splits features train test lab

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

train:
	$(PY) -m ctp.models.train_classic

test:
	.venv/bin/pytest

lab:
	.venv/bin/jupyter lab
