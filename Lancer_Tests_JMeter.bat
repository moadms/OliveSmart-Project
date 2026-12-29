@echo off
title OliveSmart - Tests de Charge & SLA Apache JMeter
color 0b
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

echo =======================================================================
echo   OLIVESMART - TESTS DE CHARGE ET PERFORMANCE APACHE JMETER 5.6.3
echo   Cibles : Frontend Proxy (:3000) + Spring Boot (:8080) + AI (:8000)
echo =======================================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\run_jmeter_loadtest.ps1" -AutoStartLocal -OpenReport
set RC=%ERRORLEVEL%

echo.
if %RC% EQU 0 (
    echo [SUCCES] Tests JMeter termines et seuils SLA respectes !
    echo Rapport HTML : %SCRIPT_DIR%reports\jmeter\html-report\index.html
) else (
    echo [ECHEC] Violation SLA ou erreur pendant le tir JMeter (code %RC%).
)
pause
exit /b %RC%
