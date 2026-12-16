@echo off
REM usage: run_tests.bat <checkpoint of the plain lift policy> <checkpoint of the DR policy>
REM run from the repo root after isaaclab_ur7e\isaac_env.bat
set EVAL=python isaaclab_ur7e\scripts\evaluate.py --task UR7e-Beaker-Lift-v0 --headless --kit_args=--/app/vulkan=false --episodes 1000 --csv beaker-lift-robustness\results.csv

for %%P in (%1 %2) do (
    %EVAL% --checkpoint %%P --label nominal --pos-noise 0
    %EVAL% --checkpoint %%P --label heavy_0.25kg --beaker-mass 0.25 --pos-noise 0
    %EVAL% --checkpoint %%P --label slippery_0.4 --beaker-friction 0.4 --pos-noise 0
    %EVAL% --checkpoint %%P --label noise_2cm --pos-noise 0.02
)
