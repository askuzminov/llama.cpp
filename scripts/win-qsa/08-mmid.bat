@echo off
rem the qwen4exp experts alone on the device with a fixed map of the experts to the tokens (test-backend-ops perf): the
rem tiles of a shape do not depend on what the kernel computes, so a probe of a stage of the expert kernel reads here
rem and not on the model, where it only moves tokens to other experts (README.md, GUFO-395-20261112.md 13.34)
setlocal
call "%~dp0_config.bat"
if not defined PY (
    echo Python 3 is required: py -3 or python on PATH
    exit /b 1
)
%PY% "%~dp0_qa.py" mmid
exit /b %ERRORLEVEL%
