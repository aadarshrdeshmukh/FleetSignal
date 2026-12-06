# Autoscaling stalls while new servers warm up

## Owner team

Capacity Engineering

## Symptoms

Queue depth and CPU rise while desired server count stays flat, or new instances repeatedly enter and leave the target pool before they can accept traffic.

## Diagnosis steps

Compare instance startup time with the health-check grace period. Inspect the maximum group size, quota headroom, scaling events and the time at which new instances first become ready.

## Fix

When the scaling grace period expires before startup completes, extend the grace period to cover observed readiness time. Validate a single added replica with capacity-owner approval before changing the whole group.

## Rollback

Restore the previous autoscaling policy if the test replica fails readiness after warm-up. Keep capacity changes under owner approval and investigate startup separately.
