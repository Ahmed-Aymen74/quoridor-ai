@echo off
REM Builds Quoridor.exe right in this folder (run on Windows, from the project folder).
REM Needs Python 3.9+ installed and on PATH.
python -m venv .build_venv || goto :err
call .build_venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install pygame pyinstaller || goto :err
REM temporary build files go inside .build_venv so the project folder stays clean
python -m PyInstaller --noconfirm --clean --onefile --windowed --name Quoridor --distpath . --workpath .build_venv\work --specpath .build_venv --exclude-module matplotlib --exclude-module pytest main.py || goto :err
echo.
echo Done. Your game is Quoridor.exe (in this folder). Saved games go to the saves folder next to it.
goto :eof
:err
echo Build failed - see the messages above.
exit /b 1
