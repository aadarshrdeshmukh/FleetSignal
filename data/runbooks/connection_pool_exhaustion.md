# Application database connection pool exhaustion

## Owner team

Application Runtime

## Symptoms

Requests stall while waiting to acquire a connection. Pool waiters rise, available connections approach zero and database execution time per query stays stable.

## Diagnosis steps

Compare connection acquisition wait with query execution time. Inspect the pool's borrowed-connection age and transaction lifetime to identify connections that remain checked out after request completion.

## Fix

For leaked pool connections, deploy the reviewed connection-release fix to a drained canary. Confirm that borrowed connections return to the pool after requests finish before restoring traffic.

## Rollback

Restore the prior application version if the canary error rate rises. Keep the affected request path limited while the owner investigates long-held connections.
