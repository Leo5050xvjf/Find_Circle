@echo off
cd /d "%~dp0"
conda run -n edcircles_gui python edcircles_gui.py
