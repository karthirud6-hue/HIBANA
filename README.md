# Hibana

Hibana is a research project on asynchronous federated learning (FedAsync) for unreliable rural networks. Clients train locally and send updates whenever connectivity allows; the server merges each update as it arrives instead of waiting for a synchronized round. Because updates from poorly connected clients can arrive late, each one is weighted by an exponential temporal decay, w = exp(-λ · staleness), so stale updates still contribute but count for less than fresh ones.

## Status

Phase 1: core temporal decay module done, FedAsync buffer next

## Run tests

```
python -m pytest tests/ -v
```
