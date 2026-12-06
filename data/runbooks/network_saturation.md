# Network surge and edge saturation

## Owner team

Network Reliability

## Symptoms

Ingress traffic surges, link utilisation approaches capacity and packet drops rise. Known customer traffic and unexpected traffic can produce similar network graphs.

## Diagnosis steps

Compare flow summaries by source group and destination with the expected traffic profile. Check scheduled campaigns, upstream link drops and application success rates. Ask the network owner to classify the surge.

## Fix

For unexpected ingress saturation, apply the preapproved edge rate-limit profile to the affected route. Monitor packet drops and successful requests from known customer traffic while the network owner investigates.

## Rollback

If legitimate clients lose service, revert the route to its prior edge profile. Keep enhanced monitoring active and coordinate upstream capacity with the network owner.
