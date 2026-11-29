# Builds the Aeris engine (PyInstaller onedir) and the small `aeris-server` sidecar launcher for Tauri.
# Run from repo root on Windows:  powershell -File desktop/sidecar/build_sidecar.ps1
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot\..\.."
Push-Location "$root\backend"
$common = @("--noconfirm", "--clean", "--distpath", "$root\desktop\build\dist", "--workpath", "$root\desktop\build\work", "--specpath", "$root\desktop\build")
uv run --no-sync --with pyinstaller pyinstaller @common --name aeris-engine --onedir --console `
  --collect-all aeris --collect-all sklearn --collect-all lightgbm --collect-all xgboost --collect-all catboost `
  --collect-all imblearn --collect-all shap --collect-all optuna --collect-all skl2onnx --collect-all onnxmltools `
  --collect-all onnxruntime --collect-all onnx --collect-all umap --collect-all pynndescent --collect-all plotly `
  --collect-all polars --collect-all uvicorn --collect-all tiktoken_ext --collect-all fastexcel --collect-all seaborn `
  --hidden-import tiktoken_ext.openai_public --exclude-module torch.utils.tensorboard --exclude-module tensorboard `
  "$root\desktop\sidecar\engine_main.py"
uv run --no-sync --with pyinstaller pyinstaller @common --name aeris-server --onefile --console "$root\desktop\sidecar\launcher.py"
Pop-Location
New-Item -ItemType Directory -Force "$root\desktop\src-tauri\binaries" | Out-Null
Copy-Item "$root\desktop\build\dist\aeris-server.exe" "$root\desktop\src-tauri\binaries\aeris-server-x86_64-pc-windows-msvc.exe" -Force
Write-Host "engine: $root\desktop\build\dist\aeris-engine  sidecar: desktop\src-tauri\binaries\aeris-server-x86_64-pc-windows-msvc.exe"
