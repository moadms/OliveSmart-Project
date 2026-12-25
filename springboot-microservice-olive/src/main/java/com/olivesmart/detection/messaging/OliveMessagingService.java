package com.olivesmart.detection.messaging;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.detection.dto.ParcelAnalysisRequest;
import com.olivesmart.detection.dto.ParcelAnalysisResponse;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.amqp.core.Message;
import org.springframework.amqp.core.MessageProperties;
import org.springframework.amqp.core.QueueInformation;
import org.springframework.amqp.rabbit.core.RabbitAdmin;
import org.springframework.amqp.rabbit.core.RabbitTemplate;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

@Service
@ConditionalOnProperty(name = "olivesmart.messaging.enabled", havingValue = "true")
public class OliveMessagingService {
    private static final Logger LOG = LoggerFactory.getLogger(OliveMessagingService.class);
    private static final int MAX_TRACKED_JOBS = 50;

    private final RabbitTemplate rabbitTemplate;
    private final RabbitAdmin rabbitAdmin;
    private final ObjectMapper objectMapper;
    private final String exchangeName;
    private final String satelliteRoutingKey;
    private final String eventsRoutingKey;
    private final String rabbitHost;
    private final int rabbitPort;
    private final Map<String, Map<String, Object>> jobStore = new ConcurrentHashMap<>();
    private final ExecutorService asyncExecutor = Executors.newFixedThreadPool(2);

    public OliveMessagingService(
            RabbitTemplate rabbitTemplate,
            RabbitAdmin rabbitAdmin,
            ObjectMapper objectMapper,
            @Value("${olivesmart.messaging.exchange:olive.analysis.exchange}") String exchangeName,
            @Value("${olivesmart.messaging.routing-keys.satellite-parcel:olive.satellite.parcel}") String satelliteRoutingKey,
            @Value("${olivesmart.messaging.routing-keys.events:olive.analysis.completed}") String eventsRoutingKey,
            @Value("${spring.rabbitmq.host:localhost}") String rabbitHost,
            @Value("${spring.rabbitmq.port:5672}") int rabbitPort) {
        this.rabbitTemplate = rabbitTemplate;
        this.rabbitAdmin = rabbitAdmin;
        this.objectMapper = objectMapper;
        this.exchangeName = exchangeName;
        this.satelliteRoutingKey = satelliteRoutingKey;
        this.eventsRoutingKey = eventsRoutingKey;
        this.rabbitHost = rabbitHost;
        this.rabbitPort = rabbitPort;
    }

    public Map<String, Object> submitSatelliteParcelAsync(ParcelAnalysisRequest request) {
        String jobId = UUID.randomUUID().toString();
        pruneOldJobsIfNeeded();
        Map<String, Object> initial = new LinkedHashMap<>();
        initial.put("jobId", jobId);
        initial.put("status", "PENDING");
        initial.put("transport", "RABBITMQ_AMQP");
        initial.put("exchange", exchangeName);
        initial.put("routingKey", satelliteRoutingKey);
        initial.put("createdAt", Instant.now().toString());
        jobStore.put(jobId, initial);

        asyncExecutor.submit(() -> executeAmqpRpcJob(jobId, request));
        return Map.copyOf(initial);
    }

    public Map<String, Object> getJobStatus(String jobId) {
        return jobStore.get(jobId);
    }

    public void publishCompletionEvent(String transportUsed, ParcelAnalysisResponse response) {
        try {
            Map<String, Object> event = new LinkedHashMap<>();
            event.put("eventId", UUID.randomUUID().toString());
            event.put("timestamp", Instant.now().toString());
            event.put("transport", transportUsed);
            event.put("totalTrees", response.totalTrees());
            event.put("healthyCount", response.healthyCount());
            event.put("stressCount", response.stressCount());
            event.put("suspectCount", response.suspectCount());
            event.put("uncertainCount", response.uncertainCount());
            event.put("inferenceTimeMs", response.inferenceTimeMs());
            event.put("modelVersion", response.model() != null ? response.model().get("version") : null);
            byte[] bytes = objectMapper.writeValueAsBytes(event);
            MessageProperties props = new MessageProperties();
            props.setContentType(MessageProperties.CONTENT_TYPE_JSON);
            rabbitTemplate.send(exchangeName, eventsRoutingKey, new Message(bytes, props));
        } catch (Exception ex) {
            LOG.warn("Non-blocking RabbitMQ event publish skipped: {}", ex.getMessage());
        }
    }

    public Map<String, Object> probeHealth() {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("enabled", true);
        info.put("host", rabbitHost);
        info.put("port", rabbitPort);
        info.put("exchange", exchangeName);
        try {
            Map<String, Object> queues = new LinkedHashMap<>();
            for (String q : List.of("satellite.parcel.q", "drone.image.q", "drone.video.q", "analysis.events.q", "dlq.errors")) {
                QueueInformation qi = rabbitAdmin.getQueueInfo(q);
                queues.put(q, qi != null
                        ? Map.of("messages", qi.getMessageCount(), "consumers", qi.getConsumerCount())
                        : Map.of("declared", false));
            }
            info.put("connected", true);
            info.put("queues", queues);
        } catch (Exception ex) {
            info.put("connected", false);
            info.put("error", ex.getMessage());
        }
        return info;
    }

    private void executeAmqpRpcJob(String jobId, ParcelAnalysisRequest request) {
        try {
            Map<String, Object> payload = new LinkedHashMap<>();
            payload.put("jobId", jobId);
            payload.put("vertices", request.vertices() != null ? request.vertices() : List.of());
            payload.put("gsd_meters_per_pixel", request.gsdMetersPerPixel() != null ? request.gsdMetersPerPixel() : 0.25);
            byte[] reqBytes = objectMapper.writeValueAsBytes(payload);
            MessageProperties props = new MessageProperties();
            props.setContentType(MessageProperties.CONTENT_TYPE_JSON);
            props.setCorrelationId(jobId);

            Message reply = rabbitTemplate.sendAndReceive(exchangeName, satelliteRoutingKey, new Message(reqBytes, props));
            if (reply == null) {
                throw new IllegalStateException("RabbitMQ worker reply timed out (no active consumer or broker unavailable)");
            }
            String json = new String(reply.getBody(), StandardCharsets.UTF_8);
            var root = objectMapper.readTree(json);
            if (root.has("error") && !"COMPLETE".equals(root.path("analysisStatus").asText())) {
                Map<String, Object> failed = new LinkedHashMap<>(jobStore.getOrDefault(jobId, Map.of()));
                failed.put("status", "FAILED");
                failed.put("error", root.path("error").asText());
                failed.put("completedAt", Instant.now().toString());
                jobStore.put(jobId, failed);
                return;
            }
            ParcelAnalysisResponse parsed = objectMapper.treeToValue(root, ParcelAnalysisResponse.class);
            Map<String, Object> done = new LinkedHashMap<>(jobStore.getOrDefault(jobId, Map.of()));
            done.put("status", "COMPLETE");
            done.put("completedAt", Instant.now().toString());
            done.put("result", parsed);
            jobStore.put(jobId, done);
            publishCompletionEvent("RABBITMQ_AMQP", parsed);
        } catch (Exception ex) {
            LOG.warn("RabbitMQ async parcel job {} failed: {}", jobId, ex.getMessage());
            Map<String, Object> failed = new LinkedHashMap<>(jobStore.getOrDefault(jobId, Map.of()));
            failed.put("status", "FAILED");
            failed.put("error", ex.getMessage());
            failed.put("completedAt", Instant.now().toString());
            jobStore.put(jobId, failed);
        }
    }

    private void pruneOldJobsIfNeeded() {
        if (jobStore.size() >= MAX_TRACKED_JOBS) {
            jobStore.keySet().stream().limit(10).forEach(jobStore::remove);
        }
    }

    @PreDestroy
    public void shutdown() {
        asyncExecutor.shutdownNow();
    }
}
