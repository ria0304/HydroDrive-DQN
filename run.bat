@echo off
REM Train everything, then build CSVs and figures (Windows CMD)
python src\run_all.py && python src\make_figures.py
