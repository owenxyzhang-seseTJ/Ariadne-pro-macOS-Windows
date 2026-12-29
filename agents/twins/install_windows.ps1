# Run from the extracted Windows x64 kit.
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$venv = Join-Path $PSScriptRoot '.venv'
if (Test-Path -LiteralPath $venv) {
    throw 'An existing .venv is present. Keep it or extract a fresh kit first.'
}
$probe = 'import sys, platform; sys.exit(0 if sys.version_info[:2] == (3,12) and platform.machine().lower() in ("amd64","x86_64") else 1)'
if ($env:ARIADNE_PRO_PYTHON) {
    $interpreter = $env:ARIADNE_PRO_PYTHON
    $flags = @()
} else {
    $interpreter = 'py'
    $flags = @('-3.12')
}
& $interpreter @flags -c $probe
if ($LASTEXITCODE -ne 0) { throw 'This kit requires x64 CPython 3.12.' }
& $interpreter @flags -m venv $venv
if ($LASTEXITCODE -ne 0) { throw 'Could not create a virtual environment.' }
$python = Join-Path $venv 'Scripts\python.exe'
& $python -m pip install --only-binary=:all: -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$env:ARIADNE_PRO_PYTHON = $python
& (Join-Path $PSScriptRoot 'ariadne-twin.cmd') doctor
if ($LASTEXITCODE -ne 0) { throw 'Native extension check failed.' }
