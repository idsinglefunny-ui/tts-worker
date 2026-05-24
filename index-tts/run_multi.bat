
:worker_loop
uv run worker_multi.py --config worker_multi.yaml
echo [%date% %time%] Worker exited, restarting in 5 seconds...
timeout /t 5 /nobreak >nul
goto worker_loop


