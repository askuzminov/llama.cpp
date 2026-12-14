@echo off
setlocal
call "%~dp0_config.bat"
rem 00-build.bat stable: the tag stable in its own worktree, an old build to compare with by hand (README)
rem 00-build.bat upstream: UPSTREAMREF (_config.bat: the master of the last merge) in its own worktree, the base of 07-kld.bat
if /i "%~1"=="stable" goto :stable
if /i "%~1"=="upstream" goto :upstream

rem msbuild does not build cuda on its own: it needs the integration files that the toolkit
rem ships in extras\visual_studio_integration. the cuda installer copies them into a visual
rem studio it finds at install time, so a studio newer than the toolkit never gets them and
rem cmake says "No CUDA toolset found", even with nvcc on PATH. -T cuda=<toolkit> sends
rem msbuild to the toolkit's own copy, and then it does not matter which studio cmake takes
set "GENARG="
set "TOOLSET="
set "CP=%CUDA_PATH%"
rem cmd expands a line before its if runs, and a substring of an undefined CP breaks that line
if not defined CP goto :cp_done
if "%CP:~-1%"=="\" set "CP=%CP:~0,-1%"
:cp_done
if not defined GENERATOR set "GENERATOR=auto"
if /i not "%GENERATOR%"=="auto" set "GENARG=-G "%GENERATOR%""
if /i not "%BACKEND%"=="cuda" goto :gen_done
if /i "%GENERATOR%"=="Ninja" goto :gen_done
if not defined CP goto :gen_ninja
if not exist "%CP%\extras\visual_studio_integration\MSBuildExtensions" goto :gen_ninja
set "TOOLSET=-T "cuda=%CP%""
goto :gen_done

:gen_ninja
rem the toolkit itself has no integration files, so msbuild is out. ninja goes to nvcc directly
if defined CP echo %CP% has no extras\visual_studio_integration\MSBuildExtensions
if not defined CP echo CUDA_PATH is not set, so the integration files cannot be found
where ninja >nul 2>&1
if errorlevel 1 goto :gen_nonvcc
where cl >nul 2>&1
if not errorlevel 1 goto :gen_ninja_ok
rem ninja calls cl itself, so it has to be on PATH. take it from the studio, as the ci does.
rem vswhere sits under "program files (x86)", and for /f hands its command to cmd /c, which
rem strips the quotes when the path holds ( or ). so the list goes through a file
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :gen_nonvcc
set "VSTMP=%~dp0vswhere.tmp"
set "VSHOST="
"%VSWHERE%" -products * -sort -property installationPath > "%VSTMP%" 2>nul
set /p VSHOST=<"%VSTMP%"
del "%VSTMP%" >nul 2>&1
if not defined VSHOST goto :gen_nonvcc
if not exist "%VSHOST%\VC\Auxiliary\Build\vcvarsall.bat" goto :gen_nonvcc
echo taking the compiler from %VSHOST%
call "%VSHOST%\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
where cl >nul 2>&1
if errorlevel 1 goto :gen_nonvcc

:gen_ninja_ok
set "GENERATOR=Ninja"
set "GENARG=-G Ninja"
echo building with ninja instead
goto :gen_done

:gen_nonvcc
echo.
echo without those files msbuild cannot build cuda, and ninja is not usable here. pick one:
echo   1. run the cuda installer again and select visual studio integration
echo   2. install ninja, then run this again
goto :failed
:gen_done
rem for ninja cmake takes the first nvcc on PATH, and it can be from another toolkit. give it
rem the one in CUDA_PATH, as -T does for msbuild. when it changes, cmake makes a new cache
set "NVCCARG="
if /i not "%BACKEND%"=="cuda" goto :nvcc_done
if defined TOOLSET goto :nvcc_done
if not defined CP goto :nvcc_done
if exist "%CP%\bin\nvcc.exe" set "NVCCARG="-DCMAKE_CUDA_COMPILER=%CP:\=/%/bin/nvcc.exe""
:nvcc_done

rem a running llama-server (serve.bat, 02-long, 03-profile) keeps its exe and dlls open. windows does not
rem let the link replace them, and bin keeps the old build next to the new parts
if not exist "%BUILD%" goto :lock_done
powershell -NoProfile -Command "$b = [IO.Path]::GetFullPath('%BUILD%').TrimEnd('\') + '\'; $p = @(Get-Process | Where-Object { try { $_.Path.StartsWith($b, [StringComparison]::OrdinalIgnoreCase) } catch { $false } }); $p | ForEach-Object { '  ' + $_.Id + '  ' + $_.Path }; if ($p.Count) { exit 3 }"
if not "%ERRORLEVEL%"=="3" goto :lock_done
echo these processes run from %BUILD%, stop them and run this again
goto :failed
:lock_done

rem the backend flags only turn a backend on, so a cache made for another one would keep
rem it, and its dlls would stay in bin. a cache also remembers its generator and its
rem toolset. start over when any of them changed
if not exist "%BUILD%\CMakeCache.txt" goto :configure
set "HAVE=cpu"
findstr /b /i /c:"GGML_VULKAN:BOOL=ON" "%BUILD%\CMakeCache.txt" >nul
if not errorlevel 1 set "HAVE=vulkan"
findstr /b /i /c:"GGML_CUDA:BOOL=ON" "%BUILD%\CMakeCache.txt" >nul
if not errorlevel 1 set "HAVE=cuda"
if /i not "%HAVE%"=="%BACKEND%" goto :wipe_backend
rem msbuild gets nvcc from the -T toolset. cmake refuses to change the toolset of a cache it
rem made, and compares the text as it is: match case too. /l keeps the \ in the path literal
if not defined TOOLSET goto :check_gen
findstr /b /l /c:"CMAKE_GENERATOR_TOOLSET:INTERNAL=cuda=%CP%" "%BUILD%\CMakeCache.txt" >nul
if errorlevel 1 goto :wipe_toolkit

:check_gen
if not defined GENARG goto :configure
findstr /b /i /c:"CMAKE_GENERATOR:INTERNAL=%GENERATOR%" "%BUILD%\CMakeCache.txt" >nul
if not errorlevel 1 goto :configure
echo %BUILD% was configured for another generator, wanted %GENERATOR%: removing it
rmdir /s /q "%BUILD%"
goto :configure

:wipe_toolkit
echo %BUILD% was configured for another cuda toolkit, wanted %CP%: removing it
rmdir /s /q "%BUILD%"
goto :configure

:wipe_backend
echo %BUILD% was configured for %HAVE%, wanted %BACKEND%: removing it
rmdir /s /q "%BUILD%"

:configure
echo building into %BUILD%, backend %BACKEND% %CMAKE_BACKEND% %GENARG% %TOOLSET% %NVCCARG%
if /i "%BACKEND%"=="cpu" echo   no cuda toolkit and no vulkan sdk found, this is a cpu only build
rem the id of the sources goes next to the binaries after a good build: _qa.py keeps the results under it
if defined PY if exist "%~dp0_qa.py" %PY% "%~dp0_qa.py" build-begin
cmake -S "%~dp0..\.." -B "%BUILD%" %GENARG% %TOOLSET% %NVCCARG% %CMAKE_BACKEND% -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
if not "%ERRORLEVEL%"=="0" goto :failed

cmake --build "%BUILD%" --config Release -j %NUMBER_OF_PROCESSORS%
if not "%ERRORLEVEL%"=="0" goto :failed

rem the binaries did not exist when _config.bat ran, resolve again
set "BIN=%BUILD%\bin\Release"
if not exist "%BIN%" set "BIN=%BUILD%\bin"

echo.
echo binaries in %BIN%
for %%f in (llama-perplexity.exe llama-quality-fork.exe llama-server.exe test-backend-ops.exe) do (
    if exist "%BIN%\%%f" (echo   ok      %%f) else (echo   MISSING %%f)
)
if defined PY if exist "%~dp0_qa.py" %PY% "%~dp0_qa.py" build-end

call :gdn_debt
if not "%ERRORLEVEL%"=="0" exit /b 1

rem the server prints the commit it was built from, it must be the commit of this checkout
set "HEADREV="
for /f %%h in ('git -C "%~dp0..\.." rev-parse --short HEAD 2^>nul') do set "HEADREV=%%h"
if not defined HEADREV exit /b 0
if not exist "%BIN%\llama-server.exe" exit /b 0
"%BIN%\llama-server.exe" --version 2>&1 | findstr /c:"commit %HEADREV%)" >nul
if errorlevel 1 goto :stale
echo   commit  %HEADREV%
exit /b 0

:stale
rem the binaries do not match the recorded sources, so their results must not be kept under them
if exist "%BIN%\qsa-build.json" del "%BIN%\qsa-build.json"
echo llama-server.exe in %BIN% is not built from %HEADREV%:
"%BIN%\llama-server.exe" --version 2>&1 | findstr /c:"version:"

:failed
echo.
echo BUILD FAILED, the binaries in %BIN% are from an earlier build, if there are any
if not defined QSA_UNATTENDED pause
exit /b 1

rem the state snapshots of the qwen4exp graph go through ggml_gated_delta_net_slots, which is the fork's name on the impl
rem behind the deprecated ggml_gated_delta_net(..., K): the K slots of one sweep are what the checkpoint rows of the
rem graph read. upstream replaces that form with one state, measured 14.12 on the pinned answer at 74K of depth at
rem +11.6% a token against the deferred rollback (MERGE-1212), so moving to it is not a fix. the direction, if upstream
rem removes the impl, is a store mode of our own op GGML_OP_GATED_DELTA_NET_LAZY, which is ours in ggml.c, the cpu op
rem and vulkan already. a removed symbol breaks the build above; this catches the silent half, where upstream drops the
rem GGML_DEPRECATED marker while the graph still asks for the slots
:gdn_debt
if defined GDN_DEBT_OK exit /b 0
set "GSRV=%~dp0..\..\src\fork\qwen4exp-fork.cpp"
set "GHDR=%~dp0..\..\ggml\include\ggml.h"
if not exist "%GSRV%" exit /b 0
if not exist "%GHDR%" exit /b 0
findstr /m /c:"ggml_gated_delta_net_slots(ctx0" "%GSRV%" >nul
if errorlevel 1 exit /b 0
findstr /m /c:"GGML_DEPRECATED(GGML_API struct ggml_tensor * ggml_gated_delta_net(" "%GHDR%" >nul
if not errorlevel 1 exit /b 0
echo.
echo GDN DEBT: the graph asks for the K state slots and upstream no longer marks ggml_gated_delta_net(..., K) deprecated.
echo   moving the graph to the replay of upstream is measured slower (+11.6%% a token, MERGE-1212), do not do it here:
echo   give GGML_OP_GATED_DELTA_NET_LAZY a snapshot store mode instead, or move the impl into the fork's own file.
echo   GDN_DEBT_OK=1 runs the steps with the debt open.
if defined QSA_UNATTENDED exit /b 1
pause
exit /b 1

:stable
if not defined PY (
    echo Python 3 is required: py -3 or python on PATH
    exit /b 1
)
%PY% "%~dp0_qa.py" build-stable
exit /b %ERRORLEVEL%

:upstream
if not defined PY (
    echo Python 3 is required: py -3 or python on PATH
    exit /b 1
)
%PY% "%~dp0_qa.py" build-upstream
exit /b %ERRORLEVEL%
