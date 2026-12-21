VENV ?= .venv
.PHONY: install lint type test demo movielens serve docker

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"
lint:
	ruff check .
type:
	mypy rsr tests scripts
test:
	pytest -q
demo:
	rsr demo
movielens:
	rsr download
	rsr --dataset movielens train
	rsr --dataset movielens evaluate
	rsr --dataset movielens gate
serve:
	RSR_AUTO_TRAIN=true uvicorn rsr.serving.api:create_app --factory --port 8000
docker:
	docker build -t llm-recsys-reranker:local .
