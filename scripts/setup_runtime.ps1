# Install the graph runtime locally; global Python packages are not replaced.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeTarget = Join-Path $projectRoot '.runtime\python'
python -m pip install --target $runtimeTarget 'langgraph==1.2.22'
if ($LASTEXITCODE -ne 0) { throw 'LangGraph installation failed.' }
Write-Output 'Local LangGraph runtime installed. Run python scripts/run_studio.py.'
