@echo off
setlocal

set PYTHON=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe
set ROOT=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV3

echo ============================================================
echo  SynthInvV3 Training  --  RTX 4090 24GB
echo  Models: convnext-tiny, ast-small, baseline  x  pitch / nopitch
echo  Dataset: ~167k samples (3 MIDI notes per preset)
echo ============================================================

REM ── 1/6  convnext-tiny-v2 (with pitch) ──────────────────────
echo.
echo [1/6] convnext-tiny-v2   (40 ep, bs=384, lr=2e-3, wd=5e-3, specaugment)
cd /d %ROOT%
%PYTHON% -m models.train ^
    --model_name    convnext-tiny-v2 ^
    --epochs        40 ^
    --batch_size    384 ^
    --lr            2e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: convnext-tiny-v2 failed & pause & exit /b 1 )

REM ── 2/6  convnext-tiny-v2-nopitch ───────────────────────────
echo.
echo [2/6] convnext-tiny-v2-nopitch   (40 ep, bs=384, lr=2e-3, wd=5e-3, specaugment)
%PYTHON% -m models.train ^
    --model_name    convnext-tiny-v2-nopitch ^
    --epochs        40 ^
    --batch_size    384 ^
    --lr            2e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: convnext-tiny-v2-nopitch failed & pause & exit /b 1 )

REM ── 3/6  ast-small-v2 (with pitch) ──────────────────────────
echo.
echo [3/6] ast-small-v2       (40 ep, bs=256, lr=1.5e-3, wd=5e-3, specaugment)
%PYTHON% -m models.train ^
    --model_name    ast-small-v2 ^
    --epochs        40 ^
    --batch_size    256 ^
    --lr            1.5e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-small-v2 failed & pause & exit /b 1 )

REM ── 4/6  ast-small-v2-nopitch ───────────────────────────────
echo.
echo [4/6] ast-small-v2-nopitch       (40 ep, bs=256, lr=1.5e-3, wd=5e-3, specaugment)
%PYTHON% -m models.train ^
    --model_name    ast-small-v2-nopitch ^
    --epochs        40 ^
    --batch_size    256 ^
    --lr            1.5e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-small-v2-nopitch failed & pause & exit /b 1 )

REM ── 5/6  baseline-v2 (with pitch) ───────────────────────────
echo.
echo [5/6] baseline-v2        (50 ep, bs=512, lr=3e-3, wd=1e-3, specaugment)
%PYTHON% -m models.train ^
    --model_name    baseline-v2 ^
    --epochs        50 ^
    --batch_size    512 ^
    --lr            3e-3 ^
    --weight_decay  1e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: baseline-v2 failed & pause & exit /b 1 )

REM ── 6/6  baseline-v2-nopitch ────────────────────────────────
echo.
echo [6/6] baseline-v2-nopitch        (50 ep, bs=512, lr=3e-3, wd=1e-3, specaugment)
%PYTHON% -m models.train ^
    --model_name    baseline-v2-nopitch ^
    --epochs        50 ^
    --batch_size    512 ^
    --lr            3e-3 ^
    --weight_decay  1e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: baseline-v2-nopitch failed & pause & exit /b 1 )

echo.
echo ============================================================
echo  All V3 training complete.
echo  Run test.py on each model to evaluate MAE:
echo    python models/test.py --model_name convnext-tiny-v2
echo    python models/test.py --model_name convnext-tiny-v2-nopitch
echo    python models/test.py --model_name ast-small-v2
echo    python models/test.py --model_name ast-small-v2-nopitch
echo    python models/test.py --model_name baseline-v2
echo    python models/test.py --model_name baseline-v2-nopitch
echo ============================================================
pause
endlocal
