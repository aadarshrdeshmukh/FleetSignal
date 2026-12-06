# Disk I/O contention during a scheduled backup

## Owner team

Data Protection

## Symptoms

Disk throughput and I/O queue depth rise during the backup window. Interactive requests wait on storage even though free disk space stays steady.

## Diagnosis steps

Overlay backup start times, disk wait and queue depth. Compare interactive read latency on hosts participating in the backup with a host outside the backup cohort.

## Fix

Throttle the backup reader through its approved bandwidth setting and stagger backup start times. Validate interactive read latency and confirm the backup still completes within its recovery objective.

## Rollback

Restore the prior backup schedule and bandwidth setting if the recovery objective is missed. Coordinate a separate backup volume with Data Protection.
