# Cloud-Agnostic MLOps Reasoning

This repo now has a local MLOps layer, but the target architecture is deliberately cloud-neutral. The goal is to make the transition from local evaluation to production mostly a matter of replacing infrastructure primitives rather than redesigning the lifecycle contract.

## What should stay invariant

These concepts should remain unchanged across local and cloud environments:

- `run_id` as the immutable execution identifier
- explicit versioning for slot-1 and embeddings
- append-only registries or registry-equivalent events
- promotion as a separate step from training/evaluation
- metric gates tied to deployment decisions
- manifests that bind code state, config state, input snapshot, artifacts, and metrics together

## Local-to-Cloud Mapping

Current local implementation:

- run manifests are JSON files
- registries are JSONL files
- active deployment is a JSON file
- artifacts live under `artifacts/`
- orchestration is manual CLI execution

Cloud-agnostic production mapping:

- `artifacts/` -> object storage bucket
- `version_registry.jsonl` -> registry table, warehouse table, or append-only event stream
- `active_deployment.json` -> deployment metadata table, config store, or parameter store entry
- Docker image -> container registry
- manual CLI invocation -> scheduler or workflow orchestrator
- `.env` secrets -> secrets manager

None of these replacements need to change the logical contract if the manifest schema and version identifiers stay stable.

## Why Airflow fits later

Airflow is a good next-step orchestrator here because the lifecycle is naturally task-based:

1. prepare context
2. run pipeline
3. validate metrics
4. register versions
5. promote candidate
6. publish report

The current branch already lays out these steps in files and docs, so a future Airflow migration can wrap the same contracts instead of inventing new ones.

## Production Split To Add Later

For the interview, a single batch job is enough. For production, I would eventually split the lifecycle into at least two paths:

- training/evaluation/registration
- scheduled scoring/publication

That matters because embeddings may refresh at a different cadence than slot-1 model retraining. The current manifest structure already supports that split by keeping slot-1 lineage and embedding lineage explicit.

## Model And Embedding Versioning

This project is not pure MLOps. It is also DevOps around embeddings and batch assets. That means production versioning should track at least:

- slot-1 decision logic version
- discovery configuration version
- embedding provider + model version
- embedding catalog signature
- scoring deployment version

In a managed environment, I would avoid treating embeddings as an invisible side effect. They should be registered as a promoted asset or asset dependency, just like a model artifact.

## Operational Concerns For A Real Rollout

The local branch intentionally does not implement these yet, but the prod design should reserve space for them:

- backfills for historical runs
- dataset retention and reproducibility policy
- artifact immutability or object versioning
- retry policy for API-backed embedding providers
- freshness alerts for embedding rebuild lag
- drift alerts on recommendation metrics
- audit trail for who promoted a run

## Recommendation

For an eventual production rollout, keep the current file-based contract as the canonical schema and move it behind managed services gradually. That gives the best balance of interview simplicity now and believable operational maturity later.
