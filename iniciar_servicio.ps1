# Arranca el servicio de inferencia (Windows PowerShell).
#   .\iniciar_servicio.ps1                       -> http://127.0.0.1:8000 (solo este equipo)
#   .\iniciar_servicio.ps1 -Direccion 0.0.0.0    -> accesible desde otros equipos de la red local
# Requiere el entorno virtual con requirements-servicio.txt (ver README, sección "Evaluación 4").
param(
    [string]$Direccion = "127.0.0.1",
    [int]$Puerto = 8000
)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Write-Host "Servicio en http://${Direccion}:${Puerto}  (Ctrl + C para detener)" -ForegroundColor Green
& $py -m uvicorn app.main:app --host $Direccion --port $Puerto
