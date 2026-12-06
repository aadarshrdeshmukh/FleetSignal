# Slow database queries and request latency

## Owner team

Database Reliability

## Symptoms

Application response time climbs while web-tier CPU and network throughput stay stable. Database spans dominate the slow requests.

## Diagnosis steps

Group slow traces by query fingerprint. Compare the query plan and rows examined against the healthy plan at similar traffic. Check whether stale statistics or a missing index increased scanned rows.

## Fix

Restore the reviewed efficient query plan on a canary connection pool. Confirm that rows examined and request latency fall together before applying the plan to the remaining pool.

## Rollback

Revert the plan override if database load rises. Restore the previous query version and route traffic back to the known healthy pool.
