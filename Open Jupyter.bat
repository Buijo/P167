@echo off
rem Starts Jupyter in this folder and opens it in the default browser (Chrome),
rem using the http://localhost link with the login token instead of a local redirect file.
rem Keep this window open while you work; close it (or press Ctrl+C) to stop Jupyter.
cd /d "%~dp0"
call "C:\Users\jbui1\anaconda3\Scripts\activate.bat" "C:\Users\jbui1\anaconda3"
jupyter notebook --ServerApp.use_redirect_file=False
pause
