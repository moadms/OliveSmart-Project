pipeline {
    agent any

    triggers {
        // Declenchement automatique sur chaque push GitHub recu via Ngrok (/github-webhook/)
        githubPush()
    }

    options {
        disableConcurrentBuilds()
        timestamps()
        buildDiscarder(logRotator(numToKeepStr: '15'))
    }

    environment {
        COMPOSE_PROJECT_NAME = 'olivesmart'
        PYTHON_BIN = 'python3'
        SONAR_HOST_URL = "${env.SONAR_HOST_URL ?: 'http://sonarqube:9000'}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
                sh '''
                    echo "Branche: ${GIT_BRANCH:-local} | Commit: $(git log -1 --pretty=format:'%h - %an (%ae) : %s')"
                '''
            }
        }

        stage('Parallel Microservices Tests & Validation') {
            parallel {
                stage('Unit Tests - Frontend Node') {
                    steps {
                        sh '''
                            mkdir -p reports
                            if command -v node >/dev/null 2>&1; then
                                node --test --experimental-test-coverage --test-reporter=lcov --test-reporter-destination=reports/node-lcov.info tests/test_frontend.js tests/test_frontend_server.js
                                node --test tests/test_frontend.js tests/test_frontend_server.js
                            else
                                CID=$(docker create -w /app node:20-alpine sh -c "mkdir -p reports && node --test --experimental-test-coverage --test-reporter=lcov --test-reporter-destination=reports/node-lcov.info tests/test_frontend.js tests/test_frontend_server.js && node --test tests/test_frontend.js tests/test_frontend_server.js")
                                docker cp "${WORKSPACE}/." "$CID:/app"
                                docker start -a "$CID"; RC=$?
                                docker cp "$CID:/app/reports/node-lcov.info" reports/node-lcov.info >/dev/null 2>&1 || true
                                docker rm -f "$CID" >/dev/null 2>&1 || true
                                exit $RC
                            fi
                        '''
                    }
                }

                stage('Unit Tests - Python AI Engine') {
                    steps {
                        sh '''
                            if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy, cv2, yaml" >/dev/null 2>&1; then
                                python3 -m unittest discover -s tests -p "test_*.py" -v
                            else
                                CID=$(docker create -w /app python:3.11-slim sh -c "apt-get update -qq && apt-get install -y -qq --no-install-recommends libgl1 libglib2.0-0 libxcb1 >/dev/null && pip install --no-cache-dir -q torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -q numpy requests pillow opencv-python-headless ultralytics && python -m unittest tests/test_microservices_infra.py -v")
                                docker cp "${WORKSPACE}/." "$CID:/app"
                                docker start -a "$CID"; RC=$?
                                docker rm -f "$CID" >/dev/null 2>&1 || true
                                exit $RC
                            fi
                        '''
                    }
                }

                stage('Build & Test - Spring Boot Maven') {
                    steps {
                        dir('springboot-microservice-olive') {
                            sh 'mvn -B clean verify package'
                        }
                    }
                    post {
                        always {
                            junit allowEmptyResults: true, testResults: 'springboot-microservice-olive/target/surefire-reports/*.xml'
                            archiveArtifacts artifacts: 'springboot-microservice-olive/target/site/jacoco/**/*', allowEmptyArchive: true
                        }
                    }
                }

                stage('Contract & Infra Validation') {
                    steps {
                        sh '''
                            docker compose -f docker-compose.yml config -q
                            docker compose -f docker-compose.cicd.yml --env-file .env.cicd.example config -q
                            test -f proto/olive_inference.proto
                            test -f ngrok/ngrok.yml
                            test -f jenkins/casc.yaml
                            test -f monitoring/prometheus/prometheus.yml
                            test -f monitoring/loki/loki-config.yml
                            test -f terraform/main.tf
                            test -f tests/jmeter/olivesmart_load_test.jmx
                            test -f tests/jmeter/verify_sla.py
                        '''
                    }
                }
            }
        }

        stage('Parallel Quality & DevSecOps Scans') {
            parallel {
                stage('SonarQube Quality & Coverage Analysis') {
                    steps {
                        sh '''
                            if curl -sf "${SONAR_HOST_URL}/api/system/status" >/dev/null 2>&1; then
                                NET=$(docker inspect "$(hostname)" --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}' 2>/dev/null | awk '{print $1}')
                                CID=$(docker create ${NET:+--network "$NET"} -w /usr/src sonarsource/sonar-scanner-cli:latest \
                                    -Dsonar.host.url="${SONAR_HOST_URL}" ${SONAR_TOKEN:+-Dsonar.token="$SONAR_TOKEN"})
                                docker cp "${WORKSPACE}/." "$CID:/usr/src"
                                docker start -a "$CID" || echo "SonarQube scan termine (verifier SONAR_TOKEN si 401)."
                                docker rm -f "$CID" >/dev/null 2>&1 || true
                            else
                                echo "SonarQube indisponible sur ${SONAR_HOST_URL} — scan ignore (demarrer avec docker-compose.cicd.yml)."
                            fi
                        '''
                    }
                }

                stage('DevSecOps - Secret Detection (Gitleaks)') {
                    steps {
                        sh '''
                            mkdir -p reports
                            CID=$(docker create zricethezav/gitleaks:latest detect --source=/repo --no-git --redact --exit-code 0 --report-format json --report-path /tmp/gitleaks-report.json)
                            docker cp "${WORKSPACE}/." "$CID:/repo"
                            docker start -a "$CID" || true
                            docker cp "$CID:/tmp/gitleaks-report.json" reports/gitleaks-report.json 2>/dev/null || true
                            docker rm -f "$CID" >/dev/null 2>&1 || true
                        '''
                    }
                }

                stage('DevSecOps - Dependency & IaC Scan (Trivy)') {
                    steps {
                        sh '''
                            mkdir -p reports
                            CID=$(docker create aquasec/trivy:latest fs --scanners vuln,misconfig,secret --severity HIGH,CRITICAL --format table --output /tmp/trivy-fs-report.txt /workspace)
                            docker cp "${WORKSPACE}/." "$CID:/workspace"
                            docker start -a "$CID" || true
                            docker cp "$CID:/tmp/trivy-fs-report.txt" reports/trivy-fs-report.txt 2>/dev/null || true
                            docker rm -f "$CID" >/dev/null 2>&1 || true
                            cat reports/trivy-fs-report.txt || true
                        '''
                    }
                }
            }
        }

        stage('Build Docker Images') {
            parallel {
                stage('Build - AI Engine & Worker') {
                    steps {
                        sh 'docker compose build ai-engine ai-worker'
                    }
                }
                stage('Build - Spring Boot Gateway') {
                    steps {
                        sh 'docker compose build springboot-gateway'
                    }
                }
                stage('Build - Frontend UI') {
                    steps {
                        sh 'docker compose build frontend-ui'
                    }
                }
            }
        }

        stage('Parallel DevSecOps Container Scans (Trivy)') {
            parallel {
                stage('Trivy - Spring Boot Gateway') {
                    steps {
                        sh '''
                            mkdir -p reports
                            docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
                                -v "${WORKSPACE}/reports:/reports" \
                                aquasec/trivy:latest image --timeout 15m --severity HIGH,CRITICAL \
                                --format table --output /reports/trivy-springboot-gateway.txt olivesmart-springboot-gateway:latest || true
                        '''
                    }
                }
                stage('Trivy - Frontend UI') {
                    steps {
                        sh '''
                            mkdir -p reports
                            docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
                                -v "${WORKSPACE}/reports:/reports" \
                                aquasec/trivy:latest image --timeout 15m --severity HIGH,CRITICAL \
                                --format table --output /reports/trivy-frontend-ui.txt olivesmart-frontend-ui:latest || true
                        '''
                    }
                }
                stage('Trivy - AI Engine') {
                    steps {
                        sh '''
                            mkdir -p reports
                            docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
                                -v "${WORKSPACE}/reports:/reports" \
                                aquasec/trivy:latest image --timeout 15m --severity HIGH,CRITICAL \
                                --format table --output /reports/trivy-ai-engine.txt olivesmart-ai-engine:latest || true
                        '''
                    }
                }
            }
        }

        stage('Deploy Microservices Stack') {
            when {
                expression {
                    !env.GIT_BRANCH || env.GIT_BRANCH == 'origin/main' || env.GIT_BRANCH == 'main' || env.BRANCH_NAME == 'main'
                }
            }
            steps {
                sh '''
                    set -e
                    for cid in $(docker ps -q --filter "publish=8080" 2>/dev/null || true); do
                        cname=$(docker inspect -f '{{.Name}}' "$cid" | sed 's|^/||')
                        case "$cname" in
                            *olivesmart*gateway*|*petclinic*)
                                docker rm -f "$cname" >/dev/null 2>&1 || true
                                ;;
                        esac
                    done

                    export SPRINGBOOT_HOST_PORT="${SPRINGBOOT_HOST_PORT:-8080}"
                    if ! docker compose up -d --build --remove-orphans; then
                        echo "[WARN] Port ${SPRINGBOOT_HOST_PORT} occupe sur l'hote — bascule automatique du port hote pour springboot-gateway..."
                        DEPLOY_OK=0
                        for port in 8082 8083 8084 8085 18080; do
                            export SPRINGBOOT_HOST_PORT="$port"
                            if docker compose up -d --remove-orphans; then
                                echo "[INFO] olivesmart-springboot-gateway expose sur :${SPRINGBOOT_HOST_PORT}->8080 (frontend-ui sur :3000 utilise http://springboot-gateway:8080)."
                                DEPLOY_OK=1
                                break
                            fi
                        done
                        if [ "$DEPLOY_OK" -ne 1 ]; then
                            exit 1
                        fi
                    fi
                    docker compose ps
                '''
            }
        }

        stage('Performance & SLA Load Tests (JMeter)') {
            when {
                expression {
                    !env.GIT_BRANCH || env.GIT_BRANCH == 'origin/main' || env.GIT_BRANCH == 'main' || env.BRANCH_NAME == 'main'
                }
            }
            steps {
                sh '''
                    set -e
                    mkdir -p reports/jmeter
                    docker compose --profile loadtest build jmeter
                    NET=$(docker inspect olivesmart-springboot-gateway --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}' | awk '{print $1}')
                    CID=$(docker create ${NET:+--network "$NET"} \
                        -e FRONTEND_HOST=frontend-ui \
                        -e FRONTEND_PORT=3000 \
                        -e GATEWAY_HOST=springboot-gateway \
                        -e GATEWAY_PORT=8080 \
                        -e AI_HOST=ai-engine \
                        -e AI_PORT=8000 \
                        -e API_THREADS="${JMETER_API_THREADS:-15}" \
                        -e API_RAMPUP="${JMETER_API_RAMPUP:-4}" \
                        -e API_LOOPS="${JMETER_API_LOOPS:-5}" \
                        -e MQ_THREADS="${JMETER_MQ_THREADS:-3}" \
                        -e MQ_LOOPS="${JMETER_MQ_LOOPS:-2}" \
                        -e AI_THREADS="${JMETER_AI_THREADS:-2}" \
                        -e AI_LOOPS="${JMETER_AI_LOOPS:-1}" \
                        -e ENABLE_ASYNC_MQ="${JMETER_ENABLE_ASYNC_MQ:-true}" \
                        -e ENABLE_AI_INFERENCE="${JMETER_ENABLE_AI_INFERENCE:-true}" \
                        olivesmart-jmeter:latest)
                    docker start -a "$CID"; RC=$?
                    docker cp "$CID:/reports/jmeter/." reports/jmeter/ 2>/dev/null || true
                    docker rm -f "$CID" >/dev/null 2>&1 || true
                    exit $RC
                '''
            }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'springboot-microservice-olive/target/*.jar, proto/*.proto, reports/**/*', allowEmptyArchive: true
        }
        failure {
            echo 'Pipeline OliveSmart en echec : consulter les logs de test, qualite ou securite.'
        }
    }
}
