@echo off
rem Extra arguments go to sim-server serve, e.g. start_flutterfly.cmd --genomes 4 --rnn-hidden 32
setlocal

cd /d "%~dp0"

if not defined FLUTTERFLY_GPUS set "FLUTTERFLY_GPUS=0"
if not defined FLUTTERFLY_BIND set "FLUTTERFLY_BIND=0.0.0.0:8080"
if not defined FLUTTERFLY_PRESET set "FLUTTERFLY_PRESET=clonal"
if not defined FLUTTERFLY_ARCHIVE_DIR set "FLUTTERFLY_ARCHIVE_DIR=./archive"
if not defined FLUTTERFLY_CHECKPOINTS_DIR set "FLUTTERFLY_CHECKPOINTS_DIR=./checkpoints"

echo Building dashboard...
pushd dashboard || exit /b %errorlevel%
call pnpm install
if errorlevel 1 (
    popd
    exit /b %errorlevel%
)
call pnpm build
if errorlevel 1 (
    popd
    exit /b %errorlevel%
)
popd

echo Starting sim-server on http://%FLUTTERFLY_BIND% (GPU %FLUTTERFLY_GPUS%, preset=%FLUTTERFLY_PRESET%)...
cargo run --release -p sim-server -- serve ^
  --gpus "%FLUTTERFLY_GPUS%" ^
  --bind "%FLUTTERFLY_BIND%" ^
  --preset "%FLUTTERFLY_PRESET%" ^
  --archive-dir "%FLUTTERFLY_ARCHIVE_DIR%" ^
  --checkpoints-dir "%FLUTTERFLY_CHECKPOINTS_DIR%" ^
  --dashboard-dir ./dashboard/dist ^
  %*
exit /b %errorlevel%
