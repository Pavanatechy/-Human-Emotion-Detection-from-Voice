$modelPath = Join-Path $PSScriptRoot 'src\model.joblib'
$env:VED_MODEL = $modelPath
Write-Host "Using model path: $env:VED_MODEL"
python -m uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
