@echo off
set PYTHONPATH=%~dp0;%~dp0src
python -m streamlit run api/streamlit_app.py