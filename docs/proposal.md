# FleetSignal deployment proposal

## Problem and scope

FleetSignal is designed to support 200 enterprise customers on a fleet of 5,000 servers. Each server reports CPU utilisation, memory utilisation, network throughput, storage utilisation, application response time and disk I/O every five minutes. Operators must recognize incidents across multiple services, distinguish real problems from routine variation and recover quickly. A queue of static alerts can obscure the incidents that affect customers. Inconsistent alert descriptions also increase the time required to identify the owner and find the correct runbook.

The proposed system scores telemetry, creates a short evidence-based incident report, retrieves operational guidance and offers an approval-gated response. The classroom implementation validates the pipeline on an offline synthetic fleet. Production deployment would validate the approach prospectively against recorded incidents, service objectives and operator feedback.

## Collection and machine learning

Agents on hosts or platform exporters sample resource counters and application timers. A collector stamps each sample with UTC time, tenant, host and metric identity before writing the values into a time-series store. Cumulative counters such as transmitted bytes can be converted to a rate over the interval. Application response times should be collected from request timing rather than inferred from host load. The ingestion service should identify gaps, reconcile duplicates and enforce units. Collectors need retry buffers and a defined approach for late samples.

The modelling stage uses a server’s recent history and historical baseline to compare the current sample with the patterns normally seen at that time. Five-minute values alone can miss slower effects, so the feature builder also calculates rolling means and standard deviations and encodes time of day on a circle. Fitting and calibration precede final testing in timestamp order. A three-sigma baseline marks observations when any metric exceeds three historical standard deviations in either direction.

Isolation Forest detects unusual combinations by repeatedly partitioning the feature space at random. An unusual point tends to be separated from other points using fewer cuts, producing a higher anomaly score. The validation data determines the contamination setting. This gives the operator a multivariate baseline with an independently calibrated operating point.

The autoencoder learns to compress normal metric patterns into a small internal representation and reconstruct the input. Familiar combinations tend to reconstruct accurately. A sudden deviation, unexpected relationship between counters or abnormal trend can increase mean squared reconstruction error. A validation percentile sets the alert threshold. A high error expresses unfamiliar telemetry and requires diagnosis from the measurements and surrounding context.

## Architecture and automated response

The production path is collector → tenant-aware event stream → time-series storage → causal feature calculation → anomaly scoring → enriched incident queue. Each queue entry carries metric values, deviations, score provenance and a bounded history. A Groq summarizer presents severity, observations, possible cause and recommended checks as validated fields. Locally embedded runbooks provide exact supporting passages and filename citations. When evidence is insufficient, the assistant reports that the answer was not found in the runbooks.

Automated alerts can reduce time to detection by grouping sustained or repeated signals and routing the event to a service owner. Include the server, timestamp, deviations and a short diagnosis for immediate review. An operator can check whether a likely cause agrees with the actual state before acting. The monitoring agent can ignore isolated low-risk variation, alert on-call, open an incident ticket or propose a bounded capacity increase. Previous incidents for the same server help distinguish recurrence from isolated noise. Keep a durable audit record of the proposal, policy checks, approval and response.

## Predictive scaling and cost

Start with a seasonal forecast built from a blend of the latest rolling utilisation average and the same quarter-hour across recent comparable weekdays. Estimate an uncertainty band from historical forecast errors. Predict one or two warm-up intervals ahead and compare forecast upper bounds with a per-service target, workload queue and configured headroom. If demand appears likely to exceed safe capacity for several consecutive forecasts, propose a pre-emptive scale-up. When demand is predicted to remain low, propose scale-down after a longer cooldown with a safe replica floor. Validate both policies against response-time objectives and fault rates. Compare capacity cost in shadow mode before enabling recommendations broadly. Savings depend on replacing persistent overprovisioning with capacity timed to actual workload.

## Volume, risks and safeguards

Each five-minute cycle generates 30,000 scalar readings. Over 288 daily cycles this is 8,640,000 readings per day and 3,153,600,000 per 365-day year. At eight bytes per number the values alone represent about 25.2 GB before identifiers, timestamps, indexes and replication. At six metrics per row, the fleet generates 1.44 million wide rows a day. Use partitioned compressed history, tenant-scoped access, retention policy and rollups for longer-range queries. Calculate features incrementally for recent windows. Send only a small fraction of enriched events to an LLM.

Treat incoming text and model outputs as untrusted. Bound input size, screen suspicious instructions and secrets, redact identifying information in logs and require schema validation. The prototype caps incremental scaling and limits alert rate. Production must bind approval to authenticated operators and a specific action, verify tenant scope, use least-privilege tool identities and audit every mutation. Add replay protection, rollback procedures and a kill switch. Monitor baseline drift, collector health, class imbalance and retrieval coverage. Review sensitive runbooks and ensure retrieval obeys tenant and role access rules.

## Rollout and measurement

1. Establish baseline telemetry integrity and label known incidents with service owners.
2. Run detectors and the forecast in shadow mode. Review fatigue, missed incidents, calibration and resource estimates by tenant and service.
3. Enable grounded summaries and local ticketing for a pilot group. Collect operator feedback and time to acknowledgement.
4. Trial approved scaling proposals under change management. Extend eligibility using measured safety, service objectives and costs.

| KPI | Measurement |
|---|---|
| Mean time to detect | Average time from verified incident onset to first qualifying alert |
| Mean time to recover | Average time from incident onset to confirmed recovery |
| False-alert rate | Operator-confirmed false alerts divided by adjudicated alerts, tracked with alert volume |
| Cost saved | Capacity spending avoided against a comparable baseline, less added operating and inference costs |
| Detection coverage | Adjudicated incidents with timely alerts divided by known incidents |
| Scaling safety | Track service objective violations and reversions after approved changes |

Compare comparable workloads and service levels with uncertainty and pilot size reported. Use agreed thresholds for moving between rollout phases.
