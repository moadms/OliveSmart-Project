FROM eclipse-temurin:17-jre-alpine

ARG JMETER_VERSION=5.6.3
ENV JMETER_HOME=/opt/apache-jmeter-${JMETER_VERSION} \
    PATH="/opt/apache-jmeter-${JMETER_VERSION}/bin:${PATH}" \
    JVM_ARGS="-Xms256m -Xmx1024m"

RUN apk add --no-cache bash curl python3 ca-certificates && \
    mkdir -p /opt /tests/jmeter /reports/jmeter && \
    curl -fsSL "https://archive.apache.org/dist/jmeter/binaries/apache-jmeter-${JMETER_VERSION}.tgz" -o /tmp/jmeter.tgz && \
    tar -xzf /tmp/jmeter.tgz -C /opt && \
    rm -f /tmp/jmeter.tgz && \
    jmeter --version

WORKDIR /workspace
COPY . /tests/jmeter/
# Entrypoint lives outside /tests/jmeter so a Windows bind-mount (CRLF) can never break it
RUN cp /tests/jmeter/entrypoint.sh /usr/local/bin/olivesmart-jmeter && \
    sed -i 's/\r$//' /usr/local/bin/olivesmart-jmeter && \
    chmod +x /usr/local/bin/olivesmart-jmeter

ENTRYPOINT ["/usr/local/bin/olivesmart-jmeter"]
