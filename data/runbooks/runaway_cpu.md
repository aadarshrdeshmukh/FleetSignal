# Runaway CPU in a batch worker

## Owner team

Compute Runtime

## Symptoms

One host shows sustained high CPU while request volume is flat. The batch queue drains slowly. Other hosts on the same release remain near their usual CPU levels.

## Diagnosis steps

Compare per-process CPU time on the affected host with a healthy peer. Check whether one batch worker started consuming cores when a particular job entered the queue. Capture the job ID and a short process profile.

## Fix

For a runaway batch worker, pause the offending job, drain the worker and replace that worker from the approved image. Check that queue age falls and CPU returns to its usual range before resuming the job at lower concurrency.

## Rollback

If replacement increases queue age, keep the job paused and restore the previous worker image and concurrency. Route unaffected jobs to a healthy worker.
