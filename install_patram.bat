@echo off
REM ==========================================================================
REM  Patram (optional AI reader) - installer.  Run AFTER install.bat.
REM  Creates .venv-patram next to .venv (the app's own .venv is not changed).
REM
REM  With internet:  just run this file. It installs the packages from the
REM                  internet and downloads the model (asks for your Hugging
REM                  Face token once; about 16 GB).
REM  Offline:        first run "python tools\fetch_patram.py --token hf_xxx" on
REM                  a PC with internet, copy models\patram and wheels\patram
REM                  here, then run this file.
REM ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo [1/4] The app is not installed yet - run install.bat first.
  goto :fail
)
for /f "delims=" %%P in ('.venv\Scripts\python.exe -c "import sys,os;print(os.path.join(sys.base_prefix,'python.exe'))"') do set "PYEXE=%%P"
echo [1/4] Using Python: %PYEXE%
if not exist .venv-patram\Scripts\python.exe (
  echo       Creating .venv-patram ...
  "%PYEXE%" -m venv .venv-patram || goto :fail
)
set "PPY=%~dp0.venv-patram\Scripts\python.exe"

echo [2/4] Installing Patram packages (torch with CUDA, transformers 4.57.6, bitsandbytes) ...
REM Use the same versions of shared packages (regex, numpy, pillow, ...) as the app's .venv:
REM Windows Application Control already allows those files, while brand-new releases can be blocked.
set "CONS=%TEMP%\patram_constraints.txt"
".venv\Scripts\python.exe" -m pip freeze --exclude torch --exclude torchvision --exclude transformers --exclude accelerate --exclude huggingface-hub --exclude huggingface_hub --exclude tokenizers --exclude protobuf > "%CONS%"
if exist wheels\patram (
  echo       from wheels\patram - offline
  "%PPY%" -m pip install --no-index --find-links wheels\patram --find-links wheels -r patram\requirements-patram.txt -c "%CONS%" || goto :fail
) else (
  echo       from the internet - about 3.5 GB, this takes a while
  "%PPY%" -m pip install --upgrade pip
  "%PPY%" -m pip install -r patram\requirements-patram.txt -c "%CONS%" --extra-index-url https://download.pytorch.org/whl/cu128 || goto :fail
)
echo       Checking that Windows allows every package to load ...
"%PPY%" -c "import regex, tokenizers, safetensors, numpy, PIL, yaml, psutil, torch, transformers, accelerate; print('      all packages load')"
if errorlevel 1 (
  echo.
  echo       A package was blocked or failed to load. If the message says "Application Control policy
  echo       has blocked this file", Windows Smart App Control / Application Control blocked it. Send
  echo       the message above so the package can be swapped for an allowed version.
  goto :fail
)
"%PPY%" -c "import torch;g=torch.cuda.is_available();v=torch.cuda.get_device_properties(0).total_memory/2**30 if g else 0;print('      torch', torch.__version__, '- GPU:', (torch.cuda.get_device_name(0)+' ('+str(round(v))+' GB)') if g else 'none');print('      WARNING: this GPU is too small for Patram (needs 8 GB or more, 16 GB recommended). You can still download the model here and copy it to the workstation.') if v<7.5 else None"

"%PPY%" tools\fetch_patram.py --check && goto :model_ok
echo [3/4] Downloading the Patram model (about 16 GB; resumes if it was interrupted) ...
echo       The model is gated: sign in at https://huggingface.co/bharatgenai/Patram1.5-7B , accept the
echo       conditions, then create a READ token at https://huggingface.co/settings/tokens
if "%HF_TOKEN%"=="" set /p HF_TOKEN=      Paste your Hugging Face token and press Enter: 
"%PPY%" tools\fetch_patram.py --model-only --token "%HF_TOKEN%" || goto :fail
:model_ok
echo [3/4] Model: models\patram\Patram1.5-7B

echo [4/4] Self-test: loading Patram and reading tests\samples\printed_page.png (first load takes a few minutes) ...
"%PPY%" -I patram\worker.py --selftest models\patram\Patram1.5-7B tests\samples\printed_page.png || goto :fail
echo.
echo Patram installed. In the app: Settings ^> Patram ^> tick "Use Patram" and the tasks to use it for.
endlocal
pause
exit /b 0

:fail
echo.
echo Patram installation stopped at the step shown above. The app itself still works without Patram.
echo Please send the messages above (or a screenshot) so the problem can be fixed.
endlocal
pause
exit /b 1
