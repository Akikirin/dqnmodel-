# Phase 0 Backup — 2026-05-20

## Status

Run the backup script if you have not already:

```powershell
cd "C:\Users\lwong\Desktop\Metaverse Recommendation Model\DQNAgent_Model\dqn-fuzzy-recommendation"
Set-ExecutionPolicy -Scope Process Bypass -Force
.\run_phase0_backup.ps1
```

Then open `PHASE0_BACKUP_RESULT.json` in this folder for commit hash and copy verification.

## Baseline description

Single-product DQN + fuzzy FAR + fuzzy TOPSIS (per-customer rescale, `closeness_raw`).
Captured **before** top-5 slate + hybrid purchase-intention reward work.

## Intended Git markers

- Branch: `baseline/single-product-topsis-20260520`
- Tag: `v1-single-product-baseline`

## Latest run (keep for comparison)

`outputs/run_20260520_150307`

## Sibling folder backup

`..\dqn-fuzzy-recommendation_backup_20260520`

## Restore

- **Code:** `git checkout v1-single-product-baseline` or use the backup folder.
- **Results only:** copy `outputs/run_20260520_150307` into your project `outputs/`.
