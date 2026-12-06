# TLS certificate expiry at the load balancer

## Owner team

Identity and Trust

## Symptoms

Clients report TLS handshake failures while backend CPU and service health stay normal. Failures can affect one hostname or listener only.

## Diagnosis steps

Inspect the certificate served for the affected hostname, its validity period and its chain. Check clock synchronisation and compare the active listener certificate with the renewal inventory.

## Fix

For an expired TLS certificate, attach the renewed certificate and its intermediate chain to one listener. Verify a handshake and hostname validation before updating other listeners.

## Rollback

If handshake verification fails, restore a previously valid certificate bundle. Escalate to Identity and Trust if the listener has no valid fallback.
