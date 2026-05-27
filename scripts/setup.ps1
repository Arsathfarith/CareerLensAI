$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param([Parameter(Mandatory = $true)][string[]]$Command)
    & $Command[0] @($Command[1..($Command.Length - 1)])
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: $($Command -join ' ')"
    }
}

if (-not (Test-Path "venv")) {
    Invoke-Checked @("python", "-m", "venv", "venv")
}

Invoke-Checked @(".\venv\Scripts\python.exe", "-m", "pip", "install", "--upgrade", "pip")
Invoke-Checked @(".\venv\Scripts\pip.exe", "install", "-r", "requirements.txt")

$dataset = Get-ChildItem "data" -Filter "*.csv" | Select-Object -First 1
if ($dataset) {
    Invoke-Checked @(".\venv\Scripts\python.exe", "scripts\train_model.py", $dataset.FullName)
}

Write-Host "Setup complete. Start the app with: .\venv\Scripts\python.exe app.py"
