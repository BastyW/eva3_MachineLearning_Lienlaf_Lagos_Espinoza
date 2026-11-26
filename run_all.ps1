# Ejecuta el pipeline completo en orden (Windows PowerShell).
# Requiere el entorno virtual creado según README.md.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
$steps = @(
    "01_descargar_datos.py",
    "02_analisis_dataset.py",
    "03_particionar_datos.py",
    "04_entrenar_cnn.py",
    "05_entrenar_transfer.py",
    "06_evaluar_modelos.py"
)
foreach ($s in $steps) {
    Write-Host "`n==================== $s ====================" -ForegroundColor Cyan
    & $py $s
    if ($LASTEXITCODE -ne 0) { throw "Falló $s" }
}
Write-Host "`nPipeline completo. Resultados en outputs/." -ForegroundColor Green
