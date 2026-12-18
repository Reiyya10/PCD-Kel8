@echo off
cd /d "%~dp0"
python main.py --data-dir data --output hasil_analisis
if errorlevel 1 (
  echo Gagal. Pastikan Python dan requirements.txt sudah terinstal.
  exit /b 1
)
python -m unittest discover -s tests -v
