$ErrorActionPreference = "Stop"
$env:STREAMLIT_CONFIG_DIR = Join-Path $PSScriptRoot ".streamlit"
Set-Location $PSScriptRoot
python -m streamlit run app.py
