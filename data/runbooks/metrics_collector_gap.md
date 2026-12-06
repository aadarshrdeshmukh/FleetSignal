# Missing telemetry from a collector heartbeat gap

## Owner team

Observability Engineering

## Symptoms

Several metric streams stop at the same timestamp while synthetic service probes remain healthy. A missing reading can look like a sudden recovery when a chart connects adjacent points.

## Diagnosis steps

Check the collector heartbeat, its outgoing queue and the last successful scrape. Compare the last timestamp on the host with the ingestion timestamp to distinguish a transport delay from a stopped collector.

## Fix

Restore the last working collector configuration and verify two consecutive five-minute scrapes. Mark the missing interval as a data gap and replay buffered samples with their original timestamps.

## Rollback

If the restored collector emits duplicates, pause the replay and return to the previous ingestion route. Deduplicate buffered samples by server, metric and original timestamp.
