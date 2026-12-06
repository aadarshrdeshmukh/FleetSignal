# Noisy neighbour on a shared host

## Owner team

Virtualisation Operations

## Symptoms

Fictional training postmortem. A single tenant experienced high response time and CPU steal while its application process CPU and request rate stayed steady.

## Diagnosis steps

Compare guest steal time with host scheduler contention. Check a similar guest on a different physical host and ask Virtualisation Operations whether another workload is competing for the same cores.

## Fix

For a confirmed noisy neighbour, drain the affected guest and migrate it to a host with spare CPU reservations. Verify guest steal time and request latency after migration.

## Rollback

If the destination develops contention, drain it and move the guest to the previous healthy placement or a second approved host. Preserve its original reservation.
