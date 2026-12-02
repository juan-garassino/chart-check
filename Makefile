.PHONY: help data prepare gpu-embed gpu-finetune pull ladder api app test
RUNPOD = cd ../runpod && uv run python launch.py start --data charts.tar --pip "keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow" --budget 2700 --disk 40
help:
	@echo "data | prepare | gpu-embed | gpu-finetune (RunPod) | pull RUN=<id> | ladder | api | app | test"
data:
	uv run python get_data.py
prepare:
	uv run python -m chartcheck.ml_logic.data
gpu-embed:
	$(RUNPOD) --job chartcheck.gpu.embed
gpu-finetune:
	$(RUNPOD) --job chartcheck.gpu.finetune
pull:
	@if [ -z "$(RUN)" ]; then echo "Usage: make pull RUN=<run id>"; exit 1; fi
	gcloud storage cp -r "gs://garassino-ml-artifacts/project-mvps/runs/$(RUN)/*" data/runs/$(RUN)/
ladder:
	uv run python -m chartcheck.ladder
api:
	uv run uvicorn chartcheck.api.fast:app --port 8001
app:
	uv run streamlit run app.py
test:
	uv run pytest -q
