package com.olivesmart.detection.grpc;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.detection.dto.GpsPoint;
import com.olivesmart.detection.dto.ParcelAnalysisRequest;
import com.olivesmart.detection.dto.ParcelAnalysisResponse;
import com.olivesmart.detection.grpc.v1.GeoPoint;
import com.olivesmart.detection.grpc.v1.ModelMetricsRequest;
import com.olivesmart.detection.grpc.v1.ModelMetricsResponse;
import com.olivesmart.detection.grpc.v1.OliveInferenceServiceGrpc;
import com.olivesmart.detection.grpc.v1.SatelliteParcelRequest;
import com.olivesmart.detection.grpc.v1.SatelliteParcelResponse;
import io.grpc.ManagedChannel;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ResponseStatusException;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

@Component
@ConditionalOnProperty(name = "olivesmart.ai.grpc.enabled", havingValue = "true")
public class OliveGrpcClient {
    private static final Logger LOG = LoggerFactory.getLogger(OliveGrpcClient.class);
    private static final int MAX_MESSAGE_BYTES = 32 * 1024 * 1024;

    private final String host;
    private final int port;
    private final ObjectMapper objectMapper;
    private final ManagedChannel channel;

    public OliveGrpcClient(
            @Value("${olivesmart.ai.grpc.host:localhost}") String host,
            @Value("${olivesmart.ai.grpc.port:50051}") int port,
            ObjectMapper objectMapper) {
        this.host = host;
        this.port = port;
        this.objectMapper = objectMapper;
        this.channel = NettyChannelBuilder.forAddress(host, port)
                .usePlaintext()
                .maxInboundMessageSize(MAX_MESSAGE_BYTES)
                .build();
        LOG.info("Initialized OliveSmart gRPC client channel to {}:{}", host, port);
    }

    public ParcelAnalysisResponse analyzeSatelliteParcel(ParcelAnalysisRequest request, Duration timeout) {
        SatelliteParcelRequest.Builder protoReq = SatelliteParcelRequest.newBuilder().setParcelId("cadastre");
        if (request.vertices() != null) {
            for (GpsPoint pt : request.vertices()) {
                protoReq.addVertices(GeoPoint.newBuilder().setLat(pt.lat()).setLng(pt.lng()).build());
            }
        }
        try {
            SatelliteParcelResponse resp = stub(timeout).analyzeSatelliteParcel(protoReq.build());
            String payloadJson = resp.getPayloadJson();
            if (payloadJson == null || payloadJson.isBlank()) {
                throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "Empty gRPC parcel payload");
            }
            return objectMapper.readValue(payloadJson, ParcelAnalysisResponse.class);
        } catch (StatusRuntimeException ex) {
            throw translateGrpcError(ex);
        } catch (ResponseStatusException ex) {
            throw ex;
        } catch (Exception ex) {
            throw analysisError(HttpStatus.BAD_GATEWAY, "Invalid gRPC parcel payload: " + ex.getMessage(), ex);
        }
    }

    public JsonNode getModelMetrics(Duration timeout) {
        try {
            ModelMetricsResponse resp = stub(timeout)
                    .getModelMetrics(ModelMetricsRequest.newBuilder().setDomain("").build());
            return objectMapper.readTree(resp.getMetadataJson());
        } catch (StatusRuntimeException ex) {
            throw translateGrpcError(ex);
        } catch (Exception ex) {
            throw analysisError(HttpStatus.BAD_GATEWAY, "Invalid gRPC metrics payload: " + ex.getMessage(), ex);
        }
    }

    public Map<String, Object> probeHealth() {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("enabled", true);
        info.put("host", host);
        info.put("port", port);
        info.put("protocol", "HTTP/2 + Protobuf");
        long t0 = System.nanoTime();
        try {
            JsonNode metrics = getModelMetrics(Duration.ofSeconds(3));
            long latencyMs = Math.round((System.nanoTime() - t0) / 1_000_000.0);
            info.put("connected", true);
            info.put("channelState", channel.getState(false).name());
            info.put("latencyMs", latencyMs);
            info.put("satelliteModel", metrics.path("satellite").path("version").asText(""));
            info.put("droneModel", metrics.path("drone").path("version").asText(""));
        } catch (Exception ex) {
            info.put("connected", false);
            info.put("channelState", channel.getState(false).name());
            info.put("error", ex.getMessage());
        }
        return info;
    }

    private OliveInferenceServiceGrpc.OliveInferenceServiceBlockingStub stub(Duration timeout) {
        return OliveInferenceServiceGrpc.newBlockingStub(channel)
                .withDeadlineAfter(Math.max(1000L, timeout.toMillis()), TimeUnit.MILLISECONDS);
    }

    private RuntimeException translateGrpcError(StatusRuntimeException ex) {
        Status.Code code = ex.getStatus().getCode();
        String description = ex.getStatus().getDescription();
        JsonNode body = parseErrorJson(description);

        if (code == Status.Code.DEADLINE_EXCEEDED) {
            return analysisError(HttpStatus.GATEWAY_TIMEOUT, "gRPC AI analysis timed out", ex);
        }
        if (code == Status.Code.FAILED_PRECONDITION) {
            return buildProblem(HttpStatus.UNPROCESSABLE_ENTITY, body, "Parcel exceeds supported coverage", ex);
        }
        if (code == Status.Code.INVALID_ARGUMENT) {
            return buildProblem(HttpStatus.BAD_REQUEST, body, "Invalid gRPC analysis request", ex);
        }
        if (code == Status.Code.UNAVAILABLE) {
            if (body != null && "MODEL_UNAVAILABLE".equals(body.path("code").asText())) {
                return buildProblem(HttpStatus.SERVICE_UNAVAILABLE, body, "Model unavailable", ex);
            }
            return new GrpcTransportUnavailableException("gRPC server unreachable at " + host + ":" + port, ex);
        }
        return buildProblem(HttpStatus.BAD_GATEWAY, body, "gRPC AI call failed (" + code + ")", ex);
    }

    private JsonNode parseErrorJson(String raw) {
        if (raw == null || !raw.trim().startsWith("{")) {
            return null;
        }
        try {
            return objectMapper.readTree(raw);
        } catch (Exception ignored) {
            return null;
        }
    }

    private ResponseStatusException buildProblem(
            HttpStatus status, JsonNode body, String defaultDetail, Throwable cause) {
        String detail = body != null && body.path("error").isTextual()
                ? body.path("error").asText()
                : defaultDetail;
        ResponseStatusException err = analysisError(status, detail, cause);
        if (body != null) {
            for (String field : List.of("code", "domain")) {
                if (body.path(field).isTextual()) {
                    err.getBody().setProperty(field, body.path(field).asText());
                }
            }
            if (body.path("coverage").isObject()) {
                err.getBody().setProperty("coverage", objectMapper.convertValue(body.get("coverage"), Map.class));
            }
        }
        return err;
    }

    private static ResponseStatusException analysisError(HttpStatus status, String detail, Throwable cause) {
        ResponseStatusException error = new ResponseStatusException(status, detail, cause);
        error.getBody().setProperty("analysisStatus", "NOT_ANALYZED");
        return error;
    }

    @PreDestroy
    public void shutdown() {
        channel.shutdown();
        try {
            channel.awaitTermination(2, TimeUnit.SECONDS);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            channel.shutdownNow();
        }
    }

    public static class GrpcTransportUnavailableException extends RuntimeException {
        public GrpcTransportUnavailableException(String message, Throwable cause) {
            super(message, cause);
        }
    }
}
