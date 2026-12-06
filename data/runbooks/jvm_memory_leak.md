# JVM heap growth after garbage collection

## Owner team

JVM Services

## Symptoms

Heap usage shows a staircase pattern. Old-generation occupancy rises after successive full garbage collections, while request volume stays steady. A rising memory utilisation line warrants this check.

## Diagnosis steps

Compare old-generation occupancy immediately after successive full garbage collections. Inspect retained-object histograms across comparable loads and identify which class keeps growing. Capture diagnostics from one replica with enough headroom.

## Fix

For a confirmed JVM cache leak, drain one replica, deploy the bounded-cache fix to that replica and compare its post-collection heap floor with a healthy peer before rolling out.

## Rollback

If canary errors rise, drain the canary and restore the last stable build. Maintain spare serving capacity while the JVM Services team reviews the heap evidence.
