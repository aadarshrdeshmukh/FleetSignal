# Disk filling from application logs

## Owner team

Storage Operations

## Symptoms

Filesystem utilisation climbs steadily on the application log volume. Write throughput can rise even when request volume is stable. The service may struggle to append audit records.

## Diagnosis steps

Compare directory growth with the log rotation schedule. Check whether rotated segments were compressed and archived. Look for a debug-level change or a process still holding a rotated file open.

## Fix

When application logs fill the disk, restore the approved rotation policy, confirm archive delivery, and reclaim only expired archived segments. Verify that free space stabilises through the next rotation.

## Rollback

If archive delivery fails, suspend reclamation and restore the previous rotation settings. Add temporary capacity with storage-owner approval while preserving required retention.
