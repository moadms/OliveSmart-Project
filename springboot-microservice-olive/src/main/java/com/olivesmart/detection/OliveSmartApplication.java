package com.olivesmart.detection;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.core.env.Environment;

@SpringBootApplication
public class OliveSmartApplication {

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
