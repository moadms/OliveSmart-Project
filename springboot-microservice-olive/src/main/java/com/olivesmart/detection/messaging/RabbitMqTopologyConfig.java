package com.olivesmart.detection.messaging;

import org.springframework.amqp.core.Binding;
import org.springframework.amqp.core.BindingBuilder;
import org.springframework.amqp.core.DirectExchange;
import org.springframework.amqp.core.Queue;
import org.springframework.amqp.core.QueueBuilder;
import org.springframework.amqp.rabbit.connection.ConnectionFactory;
import org.springframework.amqp.rabbit.core.RabbitAdmin;
import org.springframework.amqp.rabbit.core.RabbitTemplate;
import org.springframework.amqp.support.converter.Jackson2JsonMessageConverter;
import org.springframework.amqp.support.converter.MessageConverter;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
@ConditionalOnProperty(name = "olivesmart.messaging.enabled", havingValue = "true")
public class RabbitMqTopologyConfig {

    @Value("${olivesmart.messaging.exchange:olive.analysis.exchange}")
    private String exchangeName;

    @Value("${olivesmart.messaging.dlx:olive.dlx}")
    private String dlxName;

    @Value("${olivesmart.messaging.dlq:dlq.errors}")
    private String dlqName;

    @Value("${olivesmart.messaging.routing-keys.satellite-parcel:olive.satellite.parcel}")
    private String satelliteRoutingKey;

    @Value("${olivesmart.messaging.routing-keys.drone-image:olive.drone.image}")
    private String droneImageRoutingKey;

    @Value("${olivesmart.messaging.routing-keys.drone-video:olive.drone.video}")
    private String droneVideoRoutingKey;

    @Value("${olivesmart.messaging.routing-keys.events:olive.analysis.completed}")
    private String eventsRoutingKey;

    @Value("${olivesmart.messaging.queues.satellite-parcel:satellite.parcel.q}")
    private String satelliteQueueName;

    @Value("${olivesmart.messaging.queues.drone-image:drone.image.q}")
    private String droneImageQueueName;

    @Value("${olivesmart.messaging.queues.drone-video:drone.video.q}")
    private String droneVideoQueueName;

    @Value("${olivesmart.messaging.queues.events:analysis.events.q}")
    private String eventsQueueName;

    @Bean
    public DirectExchange analysisExchange() {
        return new DirectExchange(exchangeName, true, false);
    }

    @Bean
    public DirectExchange deadLetterExchange() {
        return new DirectExchange(dlxName, true, false);
    }

    @Bean
    public Queue deadLetterQueue() {
        return QueueBuilder.durable(dlqName).build();
    }

    @Bean
    public Binding deadLetterBinding() {
        return BindingBuilder.bind(deadLetterQueue()).to(deadLetterExchange()).with(dlqName);
    }

    @Bean
    public Queue satelliteParcelQueue() {
        return QueueBuilder.durable(satelliteQueueName)
                .withArgument("x-dead-letter-exchange", dlxName)
                .withArgument("x-dead-letter-routing-key", dlqName)
                .build();
    }

    @Bean
    public Binding satelliteParcelBinding() {
        return BindingBuilder.bind(satelliteParcelQueue()).to(analysisExchange()).with(satelliteRoutingKey);
    }

    @Bean
    public Queue droneImageQueue() {
        return QueueBuilder.durable(droneImageQueueName)
                .withArgument("x-dead-letter-exchange", dlxName)
                .withArgument("x-dead-letter-routing-key", dlqName)
                .build();
    }

    @Bean
    public Binding droneImageBinding() {
        return BindingBuilder.bind(droneImageQueue()).to(analysisExchange()).with(droneImageRoutingKey);
    }

    @Bean
    public Queue droneVideoQueue() {
        return QueueBuilder.durable(droneVideoQueueName)
                .withArgument("x-dead-letter-exchange", dlxName)
                .withArgument("x-dead-letter-routing-key", dlqName)
                .build();
    }

    @Bean
    public Binding droneVideoBinding() {
        return BindingBuilder.bind(droneVideoQueue()).to(analysisExchange()).with(droneVideoRoutingKey);
    }

    @Bean
    public Queue analysisEventsQueue() {
        return QueueBuilder.durable(eventsQueueName).build();
    }

    @Bean
    public Binding analysisEventsBinding() {
        return BindingBuilder.bind(analysisEventsQueue()).to(analysisExchange()).with(eventsRoutingKey);
    }

    @Bean
    public MessageConverter jacksonAmqpConverter() {
        return new Jackson2JsonMessageConverter();
    }

    @Bean
    public RabbitAdmin oliveRabbitAdmin(ConnectionFactory connectionFactory) {
        RabbitAdmin admin = new RabbitAdmin(connectionFactory);
        admin.setIgnoreDeclarationExceptions(true);
        return admin;
    }

    @Bean
    public RabbitTemplate oliveRabbitTemplate(ConnectionFactory connectionFactory, MessageConverter converter) {
        RabbitTemplate template = new RabbitTemplate(connectionFactory);
        template.setMessageConverter(converter);
        template.setReplyTimeout(120_000L);
        return template;
    }
}
