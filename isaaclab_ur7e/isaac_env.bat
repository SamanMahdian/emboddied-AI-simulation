@echo off
REM Run once per cmd window: isaaclab_ur7e\isaac_env.bat
REM Activates the Isaac Lab venv and tells it where Isaac Sim is. Change the two paths if yours differ.
set "ISAAC_PATH=C:\isaac-sim"
set "ISAACLAB_PATH=%USERPROFILE%\IsaacLab"
set "CARB_APP_PATH=%ISAAC_PATH%\kit"
set "EXP_PATH=%ISAAC_PATH%\apps"
call "%ISAACLAB_PATH%\env_isaaclab\Scripts\activate.bat"
