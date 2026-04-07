@echo off
setlocal

set PYTHON=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe
set ROOT=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV2

echo ============================================================
echo  SynthInvV2 Optimized Training Run  --  RTX 4090 24GB
echo  Key changes vs train_all.bat:
echo    - weight_decay 1e-4 -> 5e-3  (close 4.7x train/eval gap)
echo    - epochs 30 -> 40/50         (models were still converging)
echo    - convnext-base-v2, ast-base-v2, baseline-v2 added
echo    - torch.compile disabled (not supported on Windows/no Triton)
echo ============================================================

REM ── 1/5  convnext-tiny-v2 ────────────────────────────────────
REM  34M params  |  VRAM ~17.6GB @ bs=384  |  confirmed safe
REM  Primary model. 40 epochs — was still marginally improving at ep30.
REM  weight_decay 5e-3 to close the 4.7x overfitting gap. No compile (Windows).
echo.
echo [1/5] convnext-tiny-v2   (40 ep, bs=384, lr=2e-3, wd=5e-3)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    convnext-tiny-v2 ^
    --epochs        40 ^
    --batch_size    384 ^
    --lr            2e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss
if %ERRORLEVEL% neq 0 ( echo ERROR: convnext-tiny-v2 failed & pause & exit /b 1 )

REM ── 2/5  convnext-base-v2 ────────────────────────────────────
REM  ~89M params  |  VRAM ~20GB @ bs=256  |  safe on 24GB
REM  Larger backbone needs lower LR to avoid destabilising pretrained weights.
REM  fusion_hidden=512 (set in PRESETS) — already configured. No compile (Windows).
echo.
echo [2/5] convnext-base-v2   (40 ep, bs=256, lr=1e-3, wd=5e-3)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    convnext-base-v2 ^
    --epochs        40 ^
    --batch_size    256 ^
    --lr            1e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss
if %ERRORLEVEL% neq 0 ( echo ERROR: convnext-base-v2 failed & pause & exit /b 1 )

REM ── 3/5  ast-small-v2 ────────────────────────────────────────
REM  ~22M params  |  VRAM ~15GB @ bs=256  |  plenty of headroom
REM  ViTs are LR-sensitive — keep at 1.5e-3. No --compile (dynamic ViT ops).
echo.
echo [3/5] ast-small-v2       (40 ep, bs=256, lr=1.5e-3, wd=5e-3)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    ast-small-v2 ^
    --epochs        40 ^
    --batch_size    256 ^
    --lr            1.5e-3 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-small-v2 failed & pause & exit /b 1 )

REM ── 4/5  ast-base-v2 ─────────────────────────────────────────
REM  ~86M params  |  VRAM ~20GB @ bs=128  |  safe on 24GB
REM  Larger ViT: conservative LR (8e-4) and smaller batch.
REM  No --compile (ViT dynamic attention patterns).
echo.
echo [4/5] ast-base-v2        (40 ep, bs=128, lr=8e-4, wd=5e-3)
%PYTHON% %ROOT%\models\train.py ^
    --model_name    ast-base-v2 ^
    --epochs        40 ^
    --batch_size    128 ^
    --lr            8e-4 ^
    --weight_decay  5e-3 ^
    --num_workers   8 ^
    --weighted_loss
if %ERRORLEVEL% neq 0 ( echo ERROR: ast-base-v2 failed & pause & exit /b 1 )

REM ── 5/5  baseline-v2 ─────────────────────────────────────────
REM  ~3M params (custom CNN, trains from scratch)  |  VRAM ~8GB @ bs=512
REM  Trains from scratch so: higher LR, lower weight_decay, more epochs.
REM  No differential LR (no pretrained backbone).
echo.
echo [5/5] baseline-v2        (50 ep, bs=512, lr=3e-3, wd=1e-3)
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
echo  All training complete.
echo  Run test.py on each model to compare MAE:
echo    python models/test.py --model_name convnext-tiny-v2  --mss_subset 0
echo    python models/test.py --model_name convnext-base-v2  --mss_subset 0
echo    python models/test.py --model_name ast-small-v2      --mss_subset 0
echo    python models/test.py --model_name ast-base-v2       --mss_subset 0
echo    python models/test.py --model_name baseline-v2       --mss_subset 0
echo ============================================================
pause
endlocal
