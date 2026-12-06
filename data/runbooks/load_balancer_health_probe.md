# Healthy service marked unhealthy by the load balancer

## Owner team

Traffic Platform

## Symptoms

Targets fail load-balancer health checks while direct service requests succeed. The remaining healthy pool receives more traffic than usual.

## Diagnosis steps

Compare the configured health probe path, port and expected status with the service readiness endpoint. Check the target's recorded probe response and recent routing changes.

## Fix

Correct the load-balancer health probe path and port on one target group. Wait for consecutive successful probes and an ordinary user request before extending the change.

## Rollback

Restore the previous target-group probe configuration if healthy target count falls. Keep a working target group in service while Traffic Platform reviews the mismatch.
