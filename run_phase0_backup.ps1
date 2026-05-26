# Phase 0 backup — run from PowerShell:
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\run_phase0_backup.ps1

$ErrorActionPreference = 'Stop'
$proj = $PSScriptRoot
$parent = Split-Path $proj -Parent
$dest = Join-Path $parent 'dqn-fuzzy-recommendation_backup_20260520'
$log = Join-Path $proj 'PHASE0_BACKUP_RESULT.json'
$branch = 'baseline/single-product-topsis-20260520'
$tag = 'v1-single-product-baseline'
$commitMsg = 'Baseline: single-product DQN + TOPSIS saturation fix (pre slate-5)'
$tagMsg = 'Baseline: single-product DQN + TOPSIS saturation fix (pre slate-5). 2026-05-20.'

$r = [ordered]@{
    date = '2026-05-20'
    project = $proj
    backup_dest = $dest
}

try {
    Set-Location $proj
    $r.git_existed = Test-Path (Join-Path $proj '.git')

    if (-not $r.git_existed) {
        git init
        git add -A
        git commit -m $commitMsg
        $r.git_init = $true
    } else {
        $r.git_init = $false
        $dirty = git status --porcelain
        if ($dirty) {
            git add -A
            git commit -m $commitMsg
            $r.committed_pending = $true
        }
    }

    $r.commit_hash = (git rev-parse HEAD).Trim()
    git checkout -B $branch
    $r.branch = $branch
    git tag -a $tag -m $tagMsg -f
    $r.tag = $tag

    if (Test-Path $dest) {
        Remove-Item $dest -Recurse -Force
    }
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    robocopy $proj $dest /E /XD __pycache__ /R:2 /W:2 | Out-Null
    $rc = $LASTEXITCODE
    $r.robocopy_exit = $rc
    $r.copy_ok = ($rc -ge 0 -and $rc -le 7)

    $runRel = 'outputs\run_20260520_150307'
    $r.latest_run = $runRel
    $r.run_in_original = Test-Path (Join-Path $proj $runRel)
    $r.run_in_backup = Test-Path (Join-Path $dest $runRel)

    $files = Get-ChildItem $dest -Recurse -File -ErrorAction SilentlyContinue
    $r.file_count = @($files).Count
    $r.byte_size = ($files | Measure-Object -Property Length -Sum).Sum

    $readme = @"
# Phase 0 Backup — 2026-05-20

## Baseline description
Single-product DQN + fuzzy FAR + fuzzy TOPSIS (per-customer rescale, closeness_raw).
Captured **before** top-5 slate + hybrid purchase-intention reward work.

## Git markers
- Branch: ``$branch``
- Tag: ``$tag``
- Commit: ``$($r.commit_hash)``

## Latest run (preserve for paper / comparison)
``outputs/run_20260520_150307``

## Sibling folder backup
``$dest``
(Robocopy; ``__pycache__`` excluded.)

## Restore
- Code: checkout tag ``$tag`` or copy from backup folder.
- Results only: copy ``outputs/run_20260520_150307`` into a fresh checkout.
"@

    Set-Content -Path (Join-Path $proj 'BACKUP_README.md') -Value $readme -Encoding utf8
    Set-Content -Path (Join-Path $dest 'BACKUP_README.md') -Value $readme -Encoding utf8
    $r.ok = $true
} catch {
    $r.ok = $false
    $r.error = $_.Exception.Message
}

$r | ConvertTo-Json -Depth 5 | Set-Content $log -Encoding utf8
Write-Host "Phase 0 backup finished. ok=$($r.ok)"
Write-Host "Result written to: $log"
if ($r.ok) {
    Write-Host "Commit: $($r.commit_hash)"
    Write-Host "Branch: $($r.branch)  Tag: $($r.tag)"
    Write-Host "Backup: $dest  files=$($r.file_count)"
}
