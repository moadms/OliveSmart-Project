param(
    [string]$EnvFile = ".env.cicd"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

docker info --format "{{.ServerVersion}}" | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker Desktop n'est pas demarre. Lancez Docker Desktop puis reessayez."
    exit 1
}

$EnvPath = Join-Path $RepoRoot $EnvFile
if (-not (Test-Path $EnvPath)) {
    Write-Error "Fichier $EnvFile introuvable. Copiez .env.cicd.example vers .env.cicd et renseignez NGROK_AUTHTOKEN."
    exit 1
}

$EnvContent = Get-Content $EnvPath -Raw
if ($EnvContent -match "REMPLACER_PAR_VOTRE_NGROK_AUTHTOKEN" -or $EnvContent -notmatch "NGROK_AUTHTOKEN=\S+") {
    Write-Error "NGROK_AUTHTOKEN non configure dans $EnvFile. Renseignez votre cle Ngrok officielle."
    exit 1
}

Write-Output "Demarrage de Jenkins (:8081) et Ngrok (:4040 -> jenkins:8080)..."
docker compose -f docker-compose.cicd.yml --env-file $EnvPath up -d --build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output "Attente de l'URL publique Ngrok sur http://127.0.0.1:4040/api/tunnels ..."
$publicUrl = $null
for ($i = 0; $i -lt 15; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 2
        $tunnel = $resp.tunnels | Where-Object { $_.public_url -like "https://*" } | Select-Object -First 1
        if ($tunnel) {
            $publicUrl = $tunnel.public_url.TrimEnd("/")
            break
        }
    } catch {
        Start-Sleep -Seconds 2
    }
}

Write-Output "=================================================================="
Write-Output "Jenkins UI (local) : http://localhost:8081"
Write-Output "Ngrok Inspector    : http://localhost:4040"
if ($publicUrl) {
    Write-Output "GitHub Webhook URL : $publicUrl/github-webhook/"
} else {
    Write-Output "Tunnel en demarrage : consultez http://localhost:4040 pour copier l'URL HTTPS /github-webhook/"
}
Write-Output "=================================================================="
