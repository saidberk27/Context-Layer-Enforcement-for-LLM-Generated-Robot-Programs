@echo off
rem Tam ekran ProcTHOR evinde WASD ile yuru (WSL2 uzerinden)
wsl -d Ubuntu-22.04 -- bash -lc "source ~/procthor-env/bin/activate && cd \"$(wslpath '%~dp0')\" && python walk_house.py %*"
pause
