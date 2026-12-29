param(
    [ValidateSet('auto', 'docker', 'compose', 'maven', 'native')]
    [string]$Runner = 'auto',
    [int]$ApiThreads = 15,
    [int]$ApiRampup = 5,
    [int]$ApiLoops = 6,
    [int]$AiThreads = 2,
    [int]$AiLoops = 2,
    [bool]$EnableAiInference = $true,
    [bool]$EnableAsyncMq = $false,
    [double]$MaxErrorPct = 2.0,
    [double]$MaxApiP95Ms = 2500.0,
    [double]$MaxAiP95Ms = 30000.0,
    [int]$FrontendPort = 3000,
    [int]$GatewayPort = 8080,
    [int]$AiPort = 8000,
    [switch]$RebuildImage,
    [switch]$AutoStartLocal,
    [switch]$OpenReport
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $RepoRoot

$ReportDir = Join-Path $RepoRoot 'reports\jmeter'
$JmxPath = Join-Path $RepoRoot 'tests\jmeter\olivesmart_load_test.jmx'
$PayloadDir = Join-Path $RepoRoot 'tests\jmeter\payloads'
$VerifyScript = Join-Path $RepoRoot 'tests\jmeter\verify_sla.py'
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { 'python' }

function Test-HttpEndpoint([string]$Url) {
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500)
    } catch {
        return $false
    }
}

function Wait-HttpEndpoint([string]$Name, [string]$Url, [int]$TimeoutSec = 90) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Write-Host "[JMeter] Waiting for $Name ($Url)..." -ForegroundColor Cyan
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        if (Test-HttpEndpoint $Url) {
            Write-Host "[JMeter] $Name is ready." -ForegroundColor Green
            return
        }
        Start-Sleep -Seconds 2
    }
    throw "Timeout waiting for $Name at $Url"
}

$StartedProcs = @()
try {
    if ($Runner -eq 'compose') {
        Write-Host "[JMeter] Running load test inside Docker Compose network (olivesmart-net)..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
        docker compose --profile loadtest run --rm --build jmeter
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        if ($AutoStartLocal) {
            if (-not (Test-HttpEndpoint "http://127.0.0.1:$AiPort/health")) {
                Write-Host "[JMeter] Auto-starting Python AI Engine (:$AiPort)..." -ForegroundColor Yellow
                $env:PORT = "$AiPort"
                $StartedProcs += Start-Process -FilePath $PythonExe -ArgumentList 'ai_engine_server.py' -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
                Remove-Item Env:PORT -ErrorAction SilentlyContinue
            }
            if (-not (Test-HttpEndpoint "http://127.0.0.1:$GatewayPort/actuator/prometheus")) {
                $JarPath = Join-Path $RepoRoot 'springboot-microservice-olive\target\olivesmart-detection-microservice-1.0.0.jar'
                if (-not (Test-Path $JarPath)) {
                    Write-Host "[JMeter] Building Spring Boot JAR..." -ForegroundColor Yellow
                    Push-Location (Join-Path $RepoRoot 'springboot-microservice-olive')
                    mvn -B package -DskipTests
                    Pop-Location
                }
                Write-Host "[JMeter] Auto-starting Spring Boot Gateway (:$GatewayPort)..." -ForegroundColor Yellow
                $env:AI_SERVICE_HTTP_URL = "http://127.0.0.1:$AiPort"
                $StartedProcs += Start-Process -FilePath 'java' -ArgumentList @('-jar', $JarPath, "--server.port=$GatewayPort") -WorkingDirectory (Join-Path $RepoRoot 'springboot-microservice-olive') -WindowStyle Hidden -PassThru
            }
            if (-not (Test-HttpEndpoint "http://127.0.0.1:$FrontendPort/api/auth/status")) {
                Write-Host "[JMeter] Auto-starting Frontend Auth Proxy (:$FrontendPort)..." -ForegroundColor Yellow
                $env:PORT = "$FrontendPort"
                $env:OLIVESMART_AUTH_ENABLED = 'true'
                $env:OLIVESMART_GATEWAY_URL = "http://127.0.0.1:$GatewayPort"
                $env:OLIVESMART_AI_URL = "http://127.0.0.1:$AiPort"
                $StartedProcs += Start-Process -FilePath 'node' -ArgumentList 'server.js' -WorkingDirectory (Join-Path $RepoRoot 'frontend-react') -WindowStyle Hidden -PassThru
                Remove-Item Env:PORT -ErrorAction SilentlyContinue
            }

            Wait-HttpEndpoint 'AI Engine' "http://127.0.0.1:$AiPort/health" 120
            Wait-HttpEndpoint 'Spring Boot Gateway' "http://127.0.0.1:$GatewayPort/actuator/prometheus" 120
            Wait-HttpEndpoint 'Frontend Auth Proxy' "http://127.0.0.1:$FrontendPort/api/auth/status" 45
        }

        $Selected = $Runner
        if ($Selected -eq 'auto') {
            if (Get-Command jmeter -ErrorAction SilentlyContinue) {
                $Selected = 'native'
            } elseif (Get-Command docker -ErrorAction SilentlyContinue) {
                $Selected = 'docker'
            } elseif (Get-Command mvn -ErrorAction SilentlyContinue) {
                $Selected = 'maven'
            } else {
                throw "Neither jmeter, docker, nor mvn was found on PATH."
            }
        }

        New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
        $AiFlag = if ($EnableAiInference) { 'true' } else { 'false' }
        $MqFlag = if ($EnableAsyncMq) { 'true' } else { 'false' }

        if ($Selected -eq 'docker') {
            $ImageExists = $false
            docker image inspect olivesmart-jmeter:latest 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $ImageExists = $true }
            if ($RebuildImage -or -not $ImageExists) {
                Write-Host "[JMeter] Building containerized Apache JMeter 5.6.3 image..." -ForegroundColor Cyan
                docker build --no-cache -t olivesmart-jmeter:latest (Join-Path $RepoRoot 'tests\jmeter')
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            } else {
                Write-Host "[JMeter] Using existing olivesmart-jmeter:latest image (pass -RebuildImage to force rebuild)." -ForegroundColor Cyan
            }

            docker run --rm `
                --add-host=host.docker.internal:host-gateway `
                -v "${RepoRoot}/tests/jmeter:/tests/jmeter:ro" `
                -v "${ReportDir}:/reports/jmeter" `
                -e FRONTEND_HOST=host.docker.internal `
                -e FRONTEND_PORT=$FrontendPort `
                -e GATEWAY_HOST=host.docker.internal `
                -e GATEWAY_PORT=$GatewayPort `
                -e AI_HOST=host.docker.internal `
                -e AI_PORT=$AiPort `
                -e API_THREADS=$ApiThreads `
                -e API_RAMPUP=$ApiRampup `
                -e API_LOOPS=$ApiLoops `
                -e AI_THREADS=$AiThreads `
                -e AI_LOOPS=$AiLoops `
                -e ENABLE_AI_INFERENCE=$AiFlag `
                -e ENABLE_ASYNC_MQ=$MqFlag `
                -e MAX_ERROR_PCT=$MaxErrorPct `
                -e MAX_API_P95_MS=$MaxApiP95Ms `
                -e MAX_AI_P95_MS=$MaxAiP95Ms `
                olivesmart-jmeter:latest
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } elseif ($Selected -eq 'native') {
            $JtlFile = Join-Path $ReportDir 'results.jtl'
            $HtmlDir = Join-Path $ReportDir 'html-report'
            if (Test-Path $JtlFile) { Remove-Item -Force $JtlFile }
            if (Test-Path $HtmlDir) { Remove-Item -Recurse -Force $HtmlDir }

            jmeter -n -t $JmxPath -l $JtlFile -e -o $HtmlDir `
                -Jjmeter.save.saveservice.output_format=csv `
                "-JPAYLOAD_DIR=$($PayloadDir -replace '\\','/')" `
                -JFRONTEND_PORT=$FrontendPort -JGATEWAY_PORT=$GatewayPort -JAI_PORT=$AiPort `
                -JAPI_THREADS=$ApiThreads -JAPI_RAMPUP=$ApiRampup -JAPI_LOOPS=$ApiLoops `
                -JAI_THREADS=$AiThreads -JAI_LOOPS=$AiLoops `
                -JENABLE_AI_INFERENCE=$AiFlag -JENABLE_ASYNC_MQ=$MqFlag
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

            & $PythonExe $VerifyScript --jtl $JtlFile `
                --json-out (Join-Path $ReportDir 'sla-summary.json') `
                --md-out (Join-Path $ReportDir 'sla-summary.md') `
                --max-error-pct $MaxErrorPct --max-api-p95-ms $MaxApiP95Ms --max-ai-p95-ms $MaxAiP95Ms
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } elseif ($Selected -eq 'maven') {
            Write-Host "[JMeter] Running via Maven profile (-Pperf)..." -ForegroundColor Cyan
            $MavenReportsDir = Join-Path $RepoRoot 'springboot-microservice-olive\target\jmeter\reports'
            if (Test-Path $MavenReportsDir) { Remove-Item -Recurse -Force $MavenReportsDir }
            Push-Location (Join-Path $RepoRoot 'springboot-microservice-olive')
            try {
                mvn -B "jmeter:configure@configuration" "jmeter:jmeter@jmeter-tests" "jmeter:results@jmeter-tests" -Pperf `
                    "-Djmeter.frontend.port=$FrontendPort" `
                    "-Djmeter.gateway.port=$GatewayPort" `
                    "-Djmeter.ai.port=$AiPort" `
                    "-Djmeter.api.threads=$ApiThreads" `
                    "-Djmeter.api.rampup=$ApiRampup" `
                    "-Djmeter.api.loops=$ApiLoops" `
                    "-Djmeter.ai.threads=$AiThreads" `
                    "-Djmeter.ai.loops=$AiLoops" `
                    "-Djmeter.enable.ai=$AiFlag" `
                    "-Djmeter.enable.mq=$MqFlag"
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            } finally {
                Pop-Location
            }
            $MavenJtl = Get-ChildItem (Join-Path $RepoRoot 'springboot-microservice-olive\target\jmeter\results\*.csv') -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($MavenJtl) {
                & $PythonExe $VerifyScript --jtl $MavenJtl.FullName `
                    --json-out (Join-Path $ReportDir 'sla-summary.json') `
                    --md-out (Join-Path $ReportDir 'sla-summary.md') `
                    --max-error-pct $MaxErrorPct --max-api-p95-ms $MaxApiP95Ms --max-ai-p95-ms $MaxAiP95Ms
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
        }
    }

    $HtmlReportIndex = if ($Selected -eq 'maven') {
        Join-Path $RepoRoot 'springboot-microservice-olive\target\jmeter\reports\olivesmart_load_test\index.html'
    } else {
        Join-Path $ReportDir 'html-report\index.html'
    }
    if ((Test-Path $HtmlReportIndex) -and $OpenReport) {
        Start-Process $HtmlReportIndex
    }
} finally {
    foreach ($p in $StartedProcs) {
        if ($p -and -not $p.HasExited) {
            Write-Host "[JMeter] Stopping auto-started process PID $($p.Id)..." -ForegroundColor DarkGray
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
