# Failed deployment during a checkout canary

## Owner team

Release Engineering

## Symptoms

Fictional training postmortem. Checkout errors and response time rose only in the canary cohort after a new application version began serving traffic.

## Diagnosis steps

Compare the canary and stable cohorts at equal load. Check the deployment timeline and validate the current schema against the previous application version before considering rollback.

## Fix

For a failing checkout canary, pause the rollout and route traffic to the stable cohort. Release Engineering verifies schema compatibility before restoring the previous application version.

## Rollback

If the old version cannot read the current schema, leave traffic on the compatible healthy cohort and prepare a forward fix. Verify a test checkout before resuming deployment.
