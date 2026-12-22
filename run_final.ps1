# Final evaluation runner. Start Docker Desktop first.
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path

function Step([string]$label, [string[]]$pyArgs) {
    Write-Host "`n=== $label ===" -ForegroundColor Cyan
    & $py @pyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $label. Read the last error line above." -ForegroundColor Red
        exit 1
    }
}

docker ps *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker is not running. Open Docker Desktop, wait for 'Engine running', then run this script again." -ForegroundColor Red
    exit 1
}
docker compose up -d
Start-Sleep -Seconds 5

$have = & $py -c "from app.retrieve import get_client; print(' '.join(x.name for x in get_client().get_collections().collections))"
Write-Host "Collections found: $have"
if ($have -notmatch 'policies_v3') { Step "Build the v3 index" @("-m","app.ingest","--chunker","sections","--collection","policies_v3") }
if ($have -notmatch '(^|\s)policies(\s|$)') { Step "Build the baseline index" @("-m","app.ingest","--collection","policies") }

$env:RERANK = "true"; $env:RERANK_POOL = "20"
Step "Search only: final system" @("-m","eval.run_eval","--retrieval-only","--csv","data/eval/final_test.csv","--tag","f_ret_final","--collection","policies_v3")
Step "Full run: final system" @("-m","eval.run_eval","--csv","data/eval/final_test.csv","--tag","f_full_final","--collection","policies_v3","--judge","--judge-model","openai/gpt-oss-20b","--sleep","3")

$env:RERANK = "false"
Step "Search only: baseline" @("-m","eval.run_eval","--retrieval-only","--csv","data/eval/final_test.csv","--tag","f_ret_base","--collection","policies")
Step "Full run: baseline" @("-m","eval.run_eval","--csv","data/eval/final_test.csv","--tag","f_full_base","--collection","policies","--judge","--judge-model","openai/gpt-oss-20b","--sleep","3")

Remove-Item Env:RERANK, Env:RERANK_POOL -ErrorAction SilentlyContinue
Write-Host "`nAll four runs finished. Now run:  & `$py list_failures.py f_full_final   and   & `$py list_failures.py f_full_base" -ForegroundColor Green