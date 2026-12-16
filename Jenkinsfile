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

        stage('Unit Tests - Frontend Node') {
            steps {
                sh 'node --test tests/test_frontend.js tests/test_frontend_server.js'
            }
        }

        stage('Unit Tests - Python AI Engine') {
            steps {
                sh '''
                    PY=$(command -v ${PYTHON_BIN} || command -v python)
                    "$PY" -m unittest discover -s tests -p "test_*.py" -v
                '''
            }
        }

        stage('Build & Test - Spring Boot Maven') {
            steps {
                dir('springboot-microservice-olive') {
                    sh 'mvn -B test package'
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
                '''
            }
        }

        stage('Build Docker Images') {
            steps {
                sh 'docker compose build'
            }
        }

        stage('Deploy Microservices Stack') {
            when {
                branch 'main'
            }
            steps {
                sh 'docker compose up -d --remove-orphans'
            }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'springboot-microservice-olive/target/*.jar, proto/*.proto', allowEmptyArchive: true
        }
        failure {
            echo 'Pipeline OliveSmart en echec : consulter les logs de test ou de build.'
        }
    }
}
