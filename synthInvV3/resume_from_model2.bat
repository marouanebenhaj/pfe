@echo off
setlocal

set PYTHON=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe
set ROOT=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV3

echo ============================================================
echo  SynthInvV3 - Resume from model 2/6
echo  convnext-tiny-v2 already done (best MAE=0.0534)
echo ============================================================

cd /d %ROOT%

REM -- 2/6  convnext-tiny-v2-nopitch --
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

REM -- 3/6  ast-small-v2 (with pitch) --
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

REM -- 4/6  ast-small-v2-nopitch --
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

REM -- 5/6  baseline-v2 (with pitch) --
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

REM -- 6/6  baseline-v2-nopitch --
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
echo  All remaining V3 models trained.
echo ============================================================
pause
endlocal
