@echo off
setlocal

set PYTHON=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe
set ROOT=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV3

echo ============================================================
echo  SynthInvV3 Training  --  RTX 4090 24GB
echo  Dataset: ~127k samples (3 MIDI notes per preset)
echo  New vs V2: SpecAugment enabled, same architecture/hyperparams
echo ============================================================

REM ── 1/5  convnext-tiny-v2 ────────────────────────────────────
REM  34M params | VRAM ~17.6GB @ bs=384
REM  Primary model. SpecAugment: 2 time masks (T<=30) + 2 freq masks (F<=15)
echo.
echo [1/5] convnext-tiny-v2   (40 ep, bs=384, lr=2e-3, wd=5e-3, specaugment)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    convnext-tiny-v2 ^
    --epochs        40 ^
    --batch_size    384 ^
    --lr            2e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: convnext-tiny-v2 failed & pause & exit /b 1 )

REM ── 2/5  convnext-base-v2 ────────────────────────────────────
REM  ~89M params | VRAM ~20GB @ bs=256
echo.
echo [2/5] convnext-base-v2   (40 ep, bs=256, lr=1e-3, wd=5e-3, specaugment)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    convnext-base-v2 ^
    --epochs        40 ^
    --batch_size    256 ^
    --lr            1e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: convnext-base-v2 failed & pause & exit /b 1 )

REM ── 3/5  ast-small-v2 ────────────────────────────────────────
REM  ~22M params | VRAM ~15GB @ bs=256
echo.
echo [3/5] ast-small-v2       (40 ep, bs=256, lr=1.5e-3, wd=5e-3, specaugment)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    ast-small-v2 ^
    --epochs        40 ^
    --batch_size    256 ^
    --lr            1.5e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-small-v2 failed & pause & exit /b 1 )

REM ── 4/5  ast-base-v2 ─────────────────────────────────────────
REM  ~86M params | VRAM ~20GB @ bs=128
echo.
echo [4/5] ast-base-v2        (40 ep, bs=128, lr=8e-4, wd=5e-3, specaugment)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    ast-base-v2 ^
    --epochs        40 ^
    --batch_size    128 ^
    --lr            8e-4 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-base-v2 failed & pause & exit /b 1 )

REM ── 5/5  baseline-v2 ─────────────────────────────────────────
REM  ~3M params | VRAM ~8GB @ bs=512 | trains from scratch
echo.
echo [5/5] baseline-v2        (50 ep, bs=512, lr=3e-3, wd=1e-3, specaugment)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    baseline-v2 ^
    --epochs        50 ^
    --batch_size    512 ^
    --lr            3e-3 ^
    --weight_decay  1e-3 ^
    --num_workers   8 ^
    --weighted_loss ^
    --specaugment
if %ERRORLEVEL% neq 0 ( echo ERROR: baseline-v2 failed & pause & exit /b 1 )

echo.
echo ============================================================
echo  All V3 training complete.
echo  Run test.py on each model to compare MAE vs V2 baseline (0.0667):
echo    python models/test.py --model_name convnext-tiny-v2  --mss_subset 0
echo    python models/test.py --model_name convnext-base-v2  --mss_subset 0
echo    python models/test.py --model_name ast-small-v2      --mss_subset 0
echo    python models/test.py --model_name ast-base-v2       --mss_subset 0
echo    python models/test.py --model_name baseline-v2       --mss_subset 0
echo ============================================================
pause
endlocal
