@echo off
set PYTHON=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe
set ROOT=C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV2

echo ============================================================
echo  SynthInvV2 -- No-Pitch Ablation  --  RTX 4090
echo  Identical hyperparams to FiLM runs; use_pitch=False
echo ============================================================

echo.
echo [1/4] Training convnext-tiny-v2-nopitch ...
%PYTHON% %ROOT%\models\train.py ^
    --model_name convnext-tiny-v2-nopitch ^
    --epochs 40 ^
    --batch_size 384 ^
    --lr 2e-3 ^
    --weight_decay 1e-4 ^
    --num_workers 8 ^
    --weighted_loss

echo.
echo [2/4] Training convnext-base-v2-nopitch ...
%PYTHON% %ROOT%\models\train.py ^
    --model_name convnext-base-v2-nopitch ^
    --epochs 40 ^
    --batch_size 256 ^
    --lr 1e-3 ^
    --weight_decay 1e-4 ^
    --num_workers 8 ^
    --weighted_loss

echo.
echo [3/4] Training ast-small-v2-nopitch ...
%PYTHON% %ROOT%\models\train.py ^
    --model_name ast-small-v2-nopitch ^
    --epochs 40 ^
    --batch_size 256 ^
    --lr 1.5e-3 ^
    --weight_decay 1e-4 ^
    --num_workers 8 ^
    --weighted_loss

echo.
echo [4/4] Training ast-base-v2-nopitch ...
%PYTHON% %ROOT%\models\train.py ^
    --model_name ast-base-v2-nopitch ^
    --epochs 40 ^
    --batch_size 128 ^
    --lr 8e-4 ^
    --weight_decay 1e-4 ^
    --num_workers 8 ^
    --weighted_loss

echo.
echo All no-pitch ablation training complete.
pause
