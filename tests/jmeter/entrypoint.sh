#!/usr/bin/env bash
set -euo pipefail

JMX_FILE="${JMX_FILE:-/tests/jmeter/olivesmart_load_test.jmx}"
PAYLOAD_DIR="${PAYLOAD_DIR:-/tests/jmeter/payloads}"
REPORT_DIR="${REPORT_DIR:-/reports/jmeter}"
FRONTEND_HOST="${FRONTEND_HOST:-frontend-ui}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"
GATEWAY_HOST="${GATEWAY_HOST:-springboot-gateway}"
GATEWAY_PORT="${GATEWAY_PORT:-8080}"
AI_HOST="${AI_HOST:-ai-engine}"
AI_PORT="${AI_PORT:-8000}"
AUTH_USER="${AUTH_USER:-admin}"
AUTH_PASSWORD="${AUTH_PASSWORD:-OliveSmart2026!}"
API_THREADS="${API_THREADS:-15}"
API_RAMPUP="${API_RAMPUP:-5}"
API_LOOPS="${API_LOOPS:-6}"
MQ_THREADS="${MQ_THREADS:-4}"
MQ_RAMPUP="${MQ_RAMPUP:-2}"
MQ_LOOPS="${MQ_LOOPS:-3}"
AI_THREADS="${AI_THREADS:-2}"
AI_RAMPUP="${AI_RAMPUP:-2}"
AI_LOOPS="${AI_LOOPS:-2}"
ENABLE_ASYNC_MQ="${ENABLE_ASYNC_MQ:-false}"
ENABLE_AI_INFERENCE="${ENABLE_AI_INFERENCE:-true}"
MAX_ERROR_PCT="${MAX_ERROR_PCT:-2.0}"
MAX_API_P95_MS="${MAX_API_P95_MS:-2500.0}"
MAX_AI_P95_MS="${MAX_AI_P95_MS:-30000.0}"
WAIT_FOR_TARGETS="${WAIT_FOR_TARGETS:-true}"
WAIT_TIMEOUT_SEC="${WAIT_TIMEOUT_SEC:-90}"

wait_url() {
  local name="$1"
  local url="$2"
  local elapsed=0
  echo "[JMeter] Waiting for ${name} (${url})..."
  until curl -fsS --max-time 3 "$url" >/dev/null 2>&1; do
    sleep 2
    elapsed=$((elapsed + 2))
    if [ "$elapsed" -ge "$WAIT_TIMEOUT_SEC" ]; then
      echo "[JMeter ERROR] Timeout (${WAIT_TIMEOUT_SEC}s) waiting for ${name} at ${url}" >&2
      exit 1
    fi
  done
  echo "[JMeter] ${name} is UP."
}

if [ "$WAIT_FOR_TARGETS" = "true" ]; then
  wait_url "AI Engine" "http://${AI_HOST}:${AI_PORT}/health"
  wait_url "Spring Boot Gateway" "http://${GATEWAY_HOST}:${GATEWAY_PORT}/actuator/prometheus"
  wait_url "Frontend Auth Proxy" "http://${FRONTEND_HOST}:${FRONTEND_PORT}/api/auth/status"
fi

mkdir -p "${REPORT_DIR}"
rm -rf "${REPORT_DIR}/results.jtl" "${REPORT_DIR}/html-report" "${REPORT_DIR}/jmeter.log"

echo "=================================================================="
echo "  OliveSmart Apache JMeter Load Test Execution"
echo "  Targets : Frontend=${FRONTEND_HOST}:${FRONTEND_PORT} | Gateway=${GATEWAY_HOST}:${GATEWAY_PORT} | AI=${AI_HOST}:${AI_PORT}"
echo "  Profile : API(${API_THREADS}x${API_LOOPS}) | AsyncMQ=${ENABLE_ASYNC_MQ} | AI_Inference=${ENABLE_AI_INFERENCE}(${AI_THREADS}x${AI_LOOPS})"
echo "=================================================================="

jmeter -n \
  -t "${JMX_FILE}" \
  -l "${REPORT_DIR}/results.jtl" \
  -j "${REPORT_DIR}/jmeter.log" \
  -e -o "${REPORT_DIR}/html-report" \
  -Jjmeter.save.saveservice.output_format=csv \
  -JFRONTEND_HOST="${FRONTEND_HOST}" \
  -JFRONTEND_PORT="${FRONTEND_PORT}" \
  -JGATEWAY_HOST="${GATEWAY_HOST}" \
  -JGATEWAY_PORT="${GATEWAY_PORT}" \
  -JAI_HOST="${AI_HOST}" \
  -JAI_PORT="${AI_PORT}" \
  -JAUTH_USER="${AUTH_USER}" \
  -JAUTH_PASSWORD="${AUTH_PASSWORD}" \
  -JPAYLOAD_DIR="${PAYLOAD_DIR}" \
  -JAPI_THREADS="${API_THREADS}" \
  -JAPI_RAMPUP="${API_RAMPUP}" \
  -JAPI_LOOPS="${API_LOOPS}" \
  -JMQ_THREADS="${MQ_THREADS}" \
  -JMQ_RAMPUP="${MQ_RAMPUP}" \
  -JMQ_LOOPS="${MQ_LOOPS}" \
  -JAI_THREADS="${AI_THREADS}" \
  -JAI_RAMPUP="${AI_RAMPUP}" \
  -JAI_LOOPS="${AI_LOOPS}" \
  -JENABLE_ASYNC_MQ="${ENABLE_ASYNC_MQ}" \
  -JENABLE_AI_INFERENCE="${ENABLE_AI_INFERENCE}"

python3 /tests/jmeter/verify_sla.py \
  --jtl "${REPORT_DIR}/results.jtl" \
  --json-out "${REPORT_DIR}/sla-summary.json" \
  --md-out "${REPORT_DIR}/sla-summary.md" \
  --max-error-pct "${MAX_ERROR_PCT}" \
  --max-api-p95-ms "${MAX_API_P95_MS}" \
  --max-ai-p95-ms "${MAX_AI_P95_MS}"

echo "[JMeter] HTML Dashboard ready at: ${REPORT_DIR}/html-report/index.html"
