@echo off
setlocal

set PYTHON=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe
set ROOT=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV2

echo ============================================================
echo  SynthInvV2 Resume Training  --  RTX 4090 24GB
echo  convnext-tiny-v2 : DONE (all 5 splits)
echo  convnext-base-v2 : DONE (all 5 splits)
echo  ast-small-v2     : split 0 done -- resuming from split 1
echo  ast-base-v2      : not started -- all 5 splits
echo  baseline-v2      : not started -- all 5 splits
echo ============================================================

REM ── 1/3  ast-small-v2  (resume from split 1) ─────────────────
REM  Split 0 checkpoint already saved. --start_split 1 skips it.
REM  ~22M params | VRAM ~15GB @ bs=256
echo.
echo [1/3] ast-small-v2   (40 ep, bs=256, lr=1.5e-3, wd=5e-3, splits 1-4)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    ast-small-v2 ^
    --epochs        40 ^
    --batch_size    256 ^
    --lr            1.5e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --start_split   1
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-small-v2 failed & pause & exit /b 1 )

REM ── 2/3  ast-base-v2  (all 5 splits) ────────────────────────
REM  ~86M params | VRAM ~20GB @ bs=128
echo.
echo [2/3] ast-base-v2    (40 ep, bs=128, lr=8e-4, wd=5e-3, splits 0-4)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    ast-base-v2 ^
    --epochs        40 ^
    --batch_size    128 ^
    --lr            8e-4 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-base-v2 failed & pause & exit /b 1 )

REM ── 3/3  baseline-v2  (all 5 splits) ────────────────────────
REM  ~3M params | VRAM ~8GB @ bs=512 | trains from scratch
echo.
echo [3/3] baseline-v2    (50 ep, bs=512, lr=3e-3, wd=1e-3, splits 0-4)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    baseline-v2 ^
    --epochs        50 ^
    --batch_size    512 ^
    --lr            3e-3 ^
    --weight_decay  1e-3 ^
    --num_workers   8 ^
    --weighted_loss
if %ERRORLEVEL% neq 0 ( echo ERROR: baseline-v2 failed & pause & exit /b 1 )

echo.
echo ============================================================
echo  Resume training complete. All 5 models now have checkpoints.
echo  Run tests:
echo    python models/test.py --model_name convnext-tiny-v2  --mss_subset 0
echo    python models/test.py --model_name convnext-base-v2  --mss_subset 0
echo    python models/test.py --model_name ast-small-v2      --mss_subset 0
echo    python models/test.py --model_name ast-base-v2       --mss_subset 0
echo    python models/test.py --model_name baseline-v2       --mss_subset 0
echo ============================================================
pause
endlocal
