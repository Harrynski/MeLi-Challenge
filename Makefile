.PHONY: test mlops-run mlops-prepare-context mlops-run-pipeline mlops-validate mlops-register-versions mlops-report mlops-promote mlops-docker-run

test:
	.venv/bin/python -m unittest discover -s tests -v

mlops-run:
	.venv/bin/python run_mlops.py run --pipeline-config configs/default.yaml --lifecycle-config configs/mlops_local.yaml

mlops-prepare-context:
	.venv/bin/python run_mlops.py prepare-context --pipeline-config configs/default.yaml --lifecycle-config configs/mlops_local.yaml

mlops-run-pipeline:
	.venv/bin/python run_mlops.py run-pipeline --context-path $(CONTEXT_PATH)

mlops-validate:
	.venv/bin/python run_mlops.py validate --run-id $(RUN_ID) --lifecycle-config configs/mlops_local.yaml

mlops-register-versions:
	.venv/bin/python run_mlops.py register-versions --run-id $(RUN_ID) --lifecycle-config configs/mlops_local.yaml

mlops-report:
	.venv/bin/python run_mlops.py validate --run-id $(RUN_ID) --lifecycle-config configs/mlops_local.yaml

mlops-promote:
	.venv/bin/python run_mlops.py promote --run-id $(RUN_ID) --lifecycle-config configs/mlops_local.yaml

mlops-docker-run:
	docker compose -f docker-compose.local.yaml run --rm recommender-batch
