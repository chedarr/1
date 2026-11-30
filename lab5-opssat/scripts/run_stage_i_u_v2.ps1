# Stage I-U v2 runner: strict unsupervised pipeline in isolated output folders.
# Logs per-stage start/end/duration/exit code/artifact counts to
# json/opssat_ad_ae_optimization_v3/stage_i_u_unsupervised_v2/logs/stage_i_u_v2_resume.log
# Keeps per-stage stdout/stderr logs next to it.
param(
    [string[]]$Stages = @("prepare", "baseline", "discover", "variants", "freeze", "report"),
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Script = Join-Path $PSScriptRoot "stage_i_u_unsupervised_v2.py"
$OutJ = Join-Path $Root "json\opssat_ad_ae_optimization_v3\stage_i_u_unsupervised_v2"
$OutR = Join-Path $Root "reports\opssat_ad_ae_optimization_v3\stage_i_u_unsupervised_v2"
$LogDir = Join-Path $OutJ "logs"
$ResumeLog = Join-Path $LogDir "stage_i_u_v2_resume.log"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutR | Out-Null

function Now-Utc { [datetime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ss.fffZ") }

function Write-Resume([string]$Line) {
    $l = "[$(Now-Utc)] $Line"
    Write-Host $l
    Add-Content -Path $ResumeLog -Value $l -Encoding utf8
}

function Get-ArtifactStats {
    $jsons = @(Get-ChildItem -Path $OutJ -Filter *.json -File -ErrorAction SilentlyContinue)
    $bad = 0
    foreach ($j in $jsons) {
        try { Get-Content -Raw -Path $j.FullName | ConvertFrom-Json | Out-Null }
        catch { $bad++ }
    }
    $all = @(Get-ChildItem -Path $OutJ -Recurse -File -ErrorAction SilentlyContinue)
    $reports = @(Get-ChildItem -Path $OutR -Recurse -File -ErrorAction SilentlyContinue)
    [pscustomobject]@{
        Json = $jsons.Count
        BadJson = $bad
        Files = $all.Count
        ReportFiles = $reports.Count
    }
}

$expected = @(
    "input_audit.json", "baseline_reproduction.json", "threshold_selection.json",
    "threshold_grid_summary.json", "candidate_ranking.json", "scoring_results.json",
    "channel_results.json", "temporal_results.json", "latent_results.json",
    "hybrid_results.json", "feature_results.json", "training_results.json",
    "variants_comparison.json", "stability_report.json", "calibration_diagnostics.json",
    "refusal_report.json", "frozen_candidate_manifest.json", "frozen_threshold_object.json",
    "audit_report.json", "stage_i_u_final_recommendation.json", "limitations.json",
    "run_manifest.json"
)

Write-Resume "Stage I-U v2 run start; stages=$($Stages -join ',') force=$($Force.IsPresent) script=$Script"

foreach ($stage in $Stages) {
    $t0 = Get-Date
    Write-Resume "stage=$stage start"
    $outLog = Join-Path $LogDir "${stage}_stdout.log"
    $errLog = Join-Path $LogDir "${stage}_stderr.log"
    $argLine = "`"$Script`" $stage"
    if ($Force.IsPresent) { $argLine += " --force" }
    $p = Start-Process -FilePath $Py -ArgumentList $argLine -WorkingDirectory $Root `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog `
        -NoNewWindow -PassThru -Wait
    $dur = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $st = Get-ArtifactStats
    Write-Resume ("stage={0} exit={1} duration_s={2} json={3} bad_json={4} files={5} report_files={6}" -f `
        $stage, $p.ExitCode, $dur, $st.Json, $st.BadJson, $st.Files, $st.ReportFiles)
    if ($p.ExitCode -ne 0) {
        $tail = ""
        if (Test-Path $errLog) { $tail = (Get-Content $errLog -Tail 20) -join " | " }
        Write-Resume "stage=$stage FAILED stderr_tail=$tail"
        Write-Resume "Stage I-U v2 run aborted at stage=$stage"
        exit $p.ExitCode
    }
    $missing = @($expected | Where-Object { -not (Test-Path (Join-Path $OutJ $_)) })
    Write-Resume ("stage={0} expected_present={1}/{2} missing_count={3}" -f `
        $stage, ($expected.Count - $missing.Count), $expected.Count, $missing.Count)
}

$st = Get-ArtifactStats
$missing = @($expected | Where-Object { -not (Test-Path (Join-Path $OutJ $_)) })
$md = Test-Path (Join-Path $OutR "stage_i_u_report.md")
$html = Test-Path (Join-Path $OutR "stage_i_u_report.html")
Write-Resume ("Stage I-U v2 run finished; json={0} bad_json={1} missing={2} report_md={3} report_html={4}" -f `
    $st.Json, $st.BadJson, ($(if ($missing.Count -eq 0) { "none" } else { $missing -join "," })), $md, $html)
