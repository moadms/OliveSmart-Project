package com.olivesmart.detection;

import io.netty.channel.ChannelOption;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.web.reactive.function.client.WebClientCustomizer;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.context.annotation.Bean;
import org.springframework.core.env.Environment;
import org.springframework.http.client.reactive.ReactorClientHttpConnector;
import reactor.netty.http.client.HttpClient;
import reactor.netty.resources.ConnectionProvider;

import java.time.Duration;

@SpringBootApplication
public class OliveSmartApplication {

    @Bean
    public WebClientCustomizer oliveNettyWebClientCustomizer() {
        ConnectionProvider pool = ConnectionProvider.builder("olivesmart-ai-pool")
                .maxConnections(32)
                .maxIdleTime(Duration.ofSeconds(30))
                .maxLifeTime(Duration.ofMinutes(5))
                .pendingAcquireTimeout(Duration.ofSeconds(5))
                .build();
        HttpClient httpClient = HttpClient.create(pool)
                .option(ChannelOption.CONNECT_TIMEOUT_MILLIS, 2000)
                .option(ChannelOption.TCP_NODELAY, true)
                .responseTimeout(Duration.ofSeconds(180))
                .compress(true);
        return builder -> builder.clientConnector(new ReactorClientHttpConnector(httpClient));
    }

    public static void main(String[] args) {
        ConfigurableApplicationContext ctx = SpringApplication.run(OliveSmartApplication.class, args);
        Environment env = ctx.getEnvironment();
        String port = env.getProperty("local.server.port", env.getProperty("server.port", "8080"));
        boolean grpcEnabled = Boolean.parseBoolean(env.getProperty("olivesmart.ai.grpc.enabled", "false"));
        String grpcTarget = env.getProperty("olivesmart.ai.grpc.host", "localhost") + ":"
                + env.getProperty("olivesmart.ai.grpc.port", "50051");
        boolean mqEnabled = Boolean.parseBoolean(env.getProperty("olivesmart.messaging.enabled", "false"));
        String mqTarget = env.getProperty("spring.rabbitmq.host", "localhost") + ":"
                + env.getProperty("spring.rabbitmq.port", "5672");
        System.out.println("==================================================================");
        System.out.println("🌱 Microservice OliveSmart démarré sur le port " + port + " !");
        System.out.println("📡 API Cadastre     : POST http://localhost:" + port + "/api/v1/parcelles/analyser");
        System.out.println("⚡ Transport gRPC   : " + (grpcEnabled ? "ACTIF -> " + grpcTarget : "désactivé"));
        System.out.println("🐇 Broker RabbitMQ  : " + (mqEnabled ? "ACTIF -> " + mqTarget : "désactivé"));
        System.out.println("==================================================================");
    }
}
