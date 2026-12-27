$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot

try {
    $python = Join-Path $projectRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        Write-Host "Creating the project Python environment..."
        python -m venv (Join-Path $projectRoot ".venv")
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create .venv with the active Python interpreter."
        }
    }

    Write-Host "Checking backend dependencies..."
    & $python -c "import fastapi, groq, mcp, sqlalchemy"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Installing pinned backend requirements into .venv..."
        & $python -m pip install --disable-pip-version-check -r backend\requirements.txt
        if ($LASTEXITCODE -ne 0) {
            throw "Backend dependency installation failed. Check network access and backend\requirements.txt."
        }
    }

    Write-Host "Running backend regression tests..."
    & $python -m unittest -v `
        backend.evaluation.test_cart_quantity_and_allergens `
        backend.evaluation.test_agent_budget_context `
        backend.evaluation.test_agent_error_handling `
        backend.evaluation.test_mcp_confirmation `
        backend.evaluation.test_ordering_workflows
    if ($LASTEXITCODE -ne 0) {
        throw "Backend regression tests failed with exit code $LASTEXITCODE."
    }

    Write-Host "Running frontend lint..."
    npm.cmd --prefix frontend run lint
    if ($LASTEXITCODE -ne 0) {
        throw "Frontend lint failed with exit code $LASTEXITCODE."
    }

    Write-Host "Building frontend..."
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE -ne 0) {
        throw "Frontend build failed with exit code $LASTEXITCODE."
    }

    Write-Host "All local verification checks passed."
}
finally {
    Pop-Location
}
