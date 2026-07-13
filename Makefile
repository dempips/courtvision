.PHONY: dev backend frontend redis download-models train-momentum test demo validate

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONPATH := backend:src
export PATH := $(HOME)/.local/node/bin:$(PATH)

redis:
	docker compose up -d redis

backend:
	cd backend && PYTHONPATH=..:../backend:../src uv run uvicorn cvlive.main:app --reload --host 0.0.0.0 --port 8000

frontend:
	cd frontend && npm run dev

dev: redis
	@echo "Starting backend and frontend..."
	$(MAKE) backend & $(MAKE) frontend

download-models:
	PYTHONPATH=backend:src uv run python scripts/download_models.py

download-pose-dataset:
	PYTHONPATH=backend:src uv run python scripts/download_tennis_pose_dataset.py

convert-pose-dataset:
	PYTHONPATH=backend:src uv run python scripts/convert_tennis_pose_to_yolo.py

train-tennis-pose: convert-pose-dataset
	PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=backend:src uv run python scripts/train_tennis_pose.py

prepare-pose-dataset:
	PYTHONPATH=backend:src uv run python scripts/prepare_tennis_pose_dataset.py

train-momentum:
	PYTHONPATH=backend:src uv run python scripts/train_momentum.py

test:
	PYTHONPATH=backend:src uv run pytest backend/tests tests -q

demo:
	PYTHONPATH=backend:src uv run python scripts/demo.py

validate:
	PYTHONPATH=backend:src uv run python scripts/validate.py