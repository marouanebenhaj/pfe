@echo off
set PYTHON=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe
set ROOT=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV2

echo ============================================================
echo  SynthInvV2 Training  --  RTX 4090  --  batch=384
echo ============================================================

echo.
echo [1/2] Training convnext-tiny-v2 ...
%PYTHON% %ROOT%\models\train.py ^
    --model_name convnext-tiny-v2 ^
    --epochs 30 ^
    --batch_size 384 ^
    --lr 2e-3 ^
    --num_workers 8 ^
    --weighted_loss ^
    --compile

echo.
echo [2/2] Training ast-small-v2 ...
%PYTHON% %ROOT%\models\train.py ^
    --model_name ast-small-v2 ^
    --epochs 30 ^
    --batch_size 256 ^
    --lr 1.5e-3 ^
    --num_workers 8 ^
    --weighted_loss ^
    --compile

echo.
echo All training complete.
pause
