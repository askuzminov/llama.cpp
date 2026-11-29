@echo off
rem the mask of a ubatch with image tokens: the rule of the positions against the dense mask, the shape of the buffers
rem without the copy of that mask, the same greedy answers (README.md, GUFO-395-20261112.md 13.52, 13.53)
setlocal
call "%~dp0_config.bat"
if not defined PY (
    echo Python 3 is required: py -3 or python on PATH
    exit /b 1
)
%PY% "%~dp0_qa.py" mask
exit /b %ERRORLEVEL%
