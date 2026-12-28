package com.olivesmart.detection.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.olivesmart.detection.grpc.OliveGrpcClient;
import com.olivesmart.detection.messaging.OliveMessagingService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.core.codec.DecodingException;
import org.springframework.core.io.buffer.DataBufferLimitException;
import com.olivesmart.detection.dto.ExperimentalTreeModel;
import com.olivesmart.detection.dto.ExperimentalTreeRequest;
import com.olivesmart.detection.dto.ExperimentalTreeResponse;
import com.olivesmart.detection.dto.ParcelAnalysisRequest;
import com.olivesmart.detection.dto.ParcelAnalysisResponse;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import org.springframework.web.reactive.function.client.WebClientResponseException;
import org.springframework.web.server.ResponseStatusException;
import reactor.core.publisher.Mono;

import java.time.Duration;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

@Service
public class OliveDetectionService {
    private static final Logger LOG = LoggerFactory.getLogger(OliveDetectionService.class);
    private final WebClient webClient;
    private final OliveGrpcClient grpcClient;
    private final OliveMessagingService messagingService;
    private final boolean grpcEnabled;
    private final boolean grpcFallbackHttp;
    private final String aiServiceUrl;

    public OliveDetectionService(WebClient.Builder builder,
            RayCastingGeofenceService geofenceService,
            String aiServiceUrl) {
        this(builder, geofenceService, aiServiceUrl, null, null, false, true);
    }

    @Autowired
    public OliveDetectionService(WebClient.Builder builder,
            RayCastingGeofenceService geofenceService,
            @Value("${olivesmart.ai.service-url:http://localhost:8000}") String aiServiceUrl,
            @Autowired(required = false) OliveGrpcClient grpcClient,
            @Autowired(required = false) OliveMessagingService messagingService,
            @Value("${olivesmart.ai.grpc.enabled:false}") boolean grpcEnabled,
            @Value("${olivesmart.ai.grpc.fallback-http:true}") boolean grpcFallbackHttp) {
        this.aiServiceUrl = aiServiceUrl;
        this.grpcClient = grpcClient;
        this.messagingService = messagingService;
        this.grpcEnabled = grpcEnabled;
        this.grpcFallbackHttp = grpcFallbackHttp;
        this.webClient = builder.baseUrl(aiServiceUrl)
                .exchangeStrategies(ExchangeStrategies.builder()
                        .codecs(c -> c.defaultCodecs().maxInMemorySize(16 * 1024 * 1024)).build())
                .build();
    }

    public ParcelAnalysisResponse analyzeParcel(ParcelAnalysisRequest request) {
        ParcelAnalysisResponse response = null;
        String transport = "HTTP_REST";
        if (grpcClient != null && grpcEnabled) {
            try {
                response = grpcClient.analyzeSatelliteParcel(request, Duration.ofSeconds(180));
                transport = "gRPC";
                LOG.info("[gRPC :50051] Satellite parcel analyzed: {} trees", response.totalTrees());
            } catch (OliveGrpcClient.GrpcTransportUnavailableException ex) {
                if (!grpcFallbackHttp) {
                    throw analysisError(HttpStatus.SERVICE_UNAVAILABLE, ex.getMessage(), ex);
                }
                LOG.warn("gRPC unreachable ({}); falling back to HTTP REST", ex.getMessage());
            }
        }
        if (response == null) {
            Map<String, Object> payload = new HashMap<>();
            payload.put("image_base64", request.imageBase64() != null ? request.imageBase64() : "");
            payload.put("vertices", request.vertices() != null ? request.vertices() : List.of());
            payload.put("gsd_meters_per_pixel", request.gsdMetersPerPixel() != null ? request.gsdMetersPerPixel() : 0.25);
            response = requestAi(webClient.post().uri("/api/v1/analyze-parcel")
                    .bodyValue(payload).retrieve().bodyToMono(ParcelAnalysisResponse.class), Duration.ofSeconds(180));
        }
        if (response.trees() == null || !"COMPLETE".equals(response.analysisStatus())
                || response.coverage() == null || !"COMPLETE".equals(response.coverage().get("status"))
                || response.model() == null) {
            throw invalidResponse("Incomplete AI analysis response");
        }
        if (messagingService != null) {
            messagingService.publishCompletionEvent(transport, response);
        }
        return response;
    }

    public JsonNode modelMetrics() {
        if (grpcClient != null && grpcEnabled) {
            try {
                return grpcClient.getModelMetrics(Duration.ofSeconds(10));
            } catch (OliveGrpcClient.GrpcTransportUnavailableException ex) {
                if (!grpcFallbackHttp) {
                    throw analysisError(HttpStatus.SERVICE_UNAVAILABLE, ex.getMessage(), ex);
                }
                LOG.warn("gRPC metrics unreachable ({}); falling back to HTTP REST", ex.getMessage());
            }
        }
        return requestAi(webClient.get().uri("/api/v1/model-metrics").retrieve()
                .bodyToMono(JsonNode.class), Duration.ofSeconds(10));
    }

    public Map<String, Object> submitAsyncParcel(ParcelAnalysisRequest request) {
        if (messagingService == null) {
            throw analysisError(HttpStatus.SERVICE_UNAVAILABLE,
                    "RabbitMQ messaging is disabled (set SPRING_PROFILES_ACTIVE=microservices or OLIVESMART_MESSAGING_ENABLED=true)",
                    null);
        }
        return messagingService.submitSatelliteParcelAsync(request);
    }

    public Map<String, Object> getAsyncJob(String jobId) {
        if (messagingService == null) {
            throw analysisError(HttpStatus.SERVICE_UNAVAILABLE, "RabbitMQ messaging is disabled", null);
        }
        Map<String, Object> job = messagingService.getJobStatus(jobId);
        if (job == null) {
            throw analysisError(HttpStatus.NOT_FOUND, "Unknown async analysis job: " + jobId, null);
        }
        return job;
    }

    public Map<String, Object> transportStatus() {
        boolean useGrpc = grpcClient != null && grpcEnabled;
        CompletableFuture<Map<String, Object>> grpcFuture = useGrpc
                ? CompletableFuture.supplyAsync(grpcClient::probeHealth)
                : CompletableFuture.completedFuture(Map.of("enabled", false, "connected", false));
        CompletableFuture<Map<String, Object>> mqFuture = messagingService != null
                ? CompletableFuture.supplyAsync(messagingService::probeHealth)
                : CompletableFuture.completedFuture(Map.of("enabled", false, "connected", false));
        CompletableFuture<Map<String, Object>> httpFuture = CompletableFuture.supplyAsync(() -> {
            Map<String, Object> info = new LinkedHashMap<>();
            info.put("url", aiServiceUrl);
            try {
                JsonNode health = requestAi(webClient.get().uri("/health").retrieve().bodyToMono(JsonNode.class),
                        Duration.ofSeconds(2));
                info.put("connected", true);
                info.put("health", health);
            } catch (Exception ex) {
                info.put("connected", false);
                info.put("error", ex.getMessage());
            }
            return info;
        });

        Map<String, Object> status = new LinkedHashMap<>();
        status.put("preferredParcelTransport", useGrpc ? "gRPC" : "HTTP_REST");
        status.put("grpc", grpcFuture.join());
        status.put("rabbitmq", mqFuture.join());
        status.put("http", httpFuture.join());
        return status;
    }

    public ExperimentalTreeModel experimentalTreeModel() {
        return experimentalModel(Lane.TREE);
    }

    public ExperimentalTreeResponse detectExperimentalTrees(ExperimentalTreeRequest request) {
        return detectExperimental(Lane.TREE, request);
    }

    public ExperimentalTreeModel experimentalOliveModel() {
        return experimentalModel(Lane.OLIVE);
    }

    public ExperimentalTreeResponse detectExperimentalOlives(ExperimentalTreeRequest request) {
        return detectExperimental(Lane.OLIVE, request);
    }

    public ExperimentalTreeModel experimentalDroneV2Model() {
        return experimentalModel(Lane.DRONE_V2);
    }

    public ExperimentalTreeResponse detectExperimentalDroneV2(ExperimentalTreeRequest request) {
        return detectExperimental(Lane.DRONE_V2, request);
    }

    private enum Lane {
        TREE("experimental_tree", "tree", "/api/v1/experimental/tree-model", "/api/v1/experimental/tree-detection"),
        OLIVE("experimental_olive", "Olive_Tree", "/api/v1/experimental/olive-model",
                "/api/v1/experimental/olive-detection"),
        DRONE_V2("experimental_drone_v2", "Olive_Tree", "/api/v1/experimental/drone-v2-model",
                "/api/v1/experimental/drone-v2-detection");

        final String domain;
        final String className;
        final String modelPath;
        final String detectionPath;

        Lane(String domain, String className, String modelPath, String detectionPath) {
            this.domain = domain;
            this.className = className;
            this.modelPath = modelPath;
            this.detectionPath = detectionPath;
        }
    }

    private ExperimentalTreeModel experimentalModel(Lane lane) {
        ExperimentalTreeModel model = requestAi(webClient.get().uri(lane.modelPath)
                .retrieve().bodyToMono(ExperimentalTreeModel.class), Duration.ofSeconds(10));
        validateExperimentalModel(lane, model);
        return model;
    }

    private ExperimentalTreeResponse detectExperimental(Lane lane, ExperimentalTreeRequest request) {
        if (request == null || request.imageBase64() == null || request.imageBase64().isBlank()) {
            throw analysisError(HttpStatus.BAD_REQUEST, "image_base64 is required", null);
        }
        ExperimentalTreeResponse response = requestAi(webClient.post().uri(lane.detectionPath)
                .bodyValue(request).retrieve().bodyToMono(ExperimentalTreeResponse.class), Duration.ofSeconds(110));
        validateExperimentalModel(lane, response.model());
        if (!"EXPERIMENTAL_ONLY".equals(response.analysisStatus()) || !lane.className.equals(response.label())
                || response.detections() == null || response.totalDetections() == null
                || response.totalDetections() != response.detections().size()
                || response.imageWidth() == null || response.imageWidth() < 1
                || response.imageHeight() == null || response.imageHeight() < 1
                || (lane != Lane.TREE && (response.tiles() == null || response.tiles() < 1))
                || response.inferenceTimeMs() == null || response.inferenceTimeMs() < 0
                || response.warning() == null || response.warning().isBlank()) {
            throw invalidResponse("Incomplete " + lane.domain + " response");
        }
        for (ExperimentalTreeResponse.Detection detection : response.detections()) {
            if (detection == null || detection.id() == null || detection.id() < 1
                    || !Integer.valueOf(0).equals(detection.classId()) || !lane.className.equals(detection.className())
                    || !unitInterval(detection.confidence())
                    || detection.confidence() + 0.00001 < response.model().inference().confidence()
                    || !unitInterval(detection.x()) || !unitInterval(detection.y())
                    || !unitInterval(detection.w()) || detection.w() <= 0
                    || !unitInterval(detection.h()) || detection.h() <= 0
                    || detection.x() + detection.w() > 1.000002
                    || detection.y() + detection.h() > 1.000002) {
                throw invalidResponse("Invalid " + lane.domain + " detection");
            }
        }
        return response;
    }

    private void validateExperimentalModel(Lane lane, ExperimentalTreeModel model) {
        if (model == null || !"EXPERIMENTAL".equals(model.status())
                || !lane.domain.equals(model.domain()) || !lane.className.equals(model.className())
                || !Boolean.FALSE.equals(model.classIsVerifiedOlive())
                || !"experimental_drone_image".equals(model.deploymentScope())
                || model.version() == null || model.version().isBlank()
                || model.architecture() == null || !List.of("yolo11n", "yolo11s", "yolo11m").contains(model.architecture())
                || model.weightsSha256() == null || !model.weightsSha256().matches("[0-9a-f]{64}")
                || model.warning() == null || model.warning().isBlank()
                || model.dataset() == null || !model.dataset().path("independent").isBoolean()
                || model.dataset().path("independent").booleanValue()
                || model.inference() == null || model.inference().imgsz() == null || model.inference().imgsz() < 32
                || !unitInterval(model.inference().confidence()) || model.inference().confidence() <= 0
                || !unitInterval(model.inference().iou()) || model.inference().iou() <= 0
                || model.inference().maxDet() == null || model.inference().maxDet() < 1
                || (lane != Lane.TREE && !validTiling(lane, model))
                || (lane == Lane.DRONE_V2 && !validExternalHoldout(model))) {
            throw invalidResponse("Unverified " + lane.domain + " model metadata");
        }
    }

    private static boolean validTiling(Lane lane, ExperimentalTreeModel model) {
        ExperimentalTreeModel.Inference inference = model.inference();
        String expectedMode = lane == Lane.DRONE_V2 ? "tile1440" : "tile960";
        return expectedMode.equals(inference.mode())
                && inference.tileSize() != null && inference.tileSize() >= inference.imgsz()
                && inference.tileStride() != null && inference.tileStride() >= 1
                && inference.tileStride() <= inference.tileSize()
                && unitInterval(inference.predictionFloor())
                && inference.predictionFloor() <= inference.confidence()
                && (model.test() == null || model.test().isNull())
                && model.validation() != null && model.validation().path("F1").isNumber();
    }

    private static boolean validExternalHoldout(ExperimentalTreeModel model) {
        JsonNode external = model.externalHoldout();
        return external != null
                && "SPADE OC2, Zenodo record 21510492, CC BY 4.0".equals(external.path("source").asText())
                && external.path("species_verified").isBoolean()
                && !external.path("species_verified").booleanValue()
                && external.path("independent_site_count").asInt() == 1
                && external.path("independent_flight_count").asInt() == 1
                && external.path("tiles").asInt() == 19
                && external.path("objects").asInt() == 482
                && external.path("verified_negative_scenes").asInt() == 0
                && external.path("tile1440").path("AP50").isNumber()
                && external.path("tile1440").path("F1").isNumber();
    }

    private static boolean unitInterval(Double value) {
        return value != null && Double.isFinite(value) && value >= 0 && value <= 1;
    }

    private ResponseStatusException invalidResponse(String detail) {
        LOG.warn("Python AI contract violation: {}", detail);
        return analysisError(HttpStatus.BAD_GATEWAY, detail, null);
    }

    private static ResponseStatusException analysisError(HttpStatus status, String detail, Throwable cause) {
        ResponseStatusException error = new ResponseStatusException(status, detail, cause);
        error.getBody().setProperty("analysisStatus", "NOT_ANALYZED");
        return error;
    }

    private <T> T requestAi(Mono<T> request, Duration timeout) {
        try {
            T response = request.timeout(timeout).block();
            if (response == null) throw invalidResponse("Empty AI response");
            return response;
        } catch (WebClientResponseException ex) {
            LOG.warn("Python analysis failed with status {}", ex.getStatusCode());
            HttpStatus status = switch (ex.getStatusCode().value()) {
                case 400 -> HttpStatus.BAD_REQUEST;
                case 413 -> HttpStatus.PAYLOAD_TOO_LARGE;
                case 415 -> HttpStatus.UNSUPPORTED_MEDIA_TYPE;
                case 422 -> HttpStatus.UNPROCESSABLE_ENTITY;
                case 503 -> HttpStatus.SERVICE_UNAVAILABLE;
                case 504 -> HttpStatus.GATEWAY_TIMEOUT;
                default -> HttpStatus.BAD_GATEWAY;
            };
            ResponseStatusException error = analysisError(status, "AI analysis failed", ex);
            try {
                JsonNode body = ex.getResponseBodyAs(JsonNode.class);
                if (body != null) {
                    if (body.path("error").isTextual()) {
                        error.setDetail(body.path("error").asText());
                    }
                    for (String field : List.of("code", "domain")) {
                        if (body.path(field).isTextual()) {
                            error.getBody().setProperty(field, body.path(field).asText());
                        }
                    }
                    if (body.path("coverage").isObject()) {
                        error.getBody().setProperty("coverage", body.get("coverage"));
                    }
                }
            } catch (DecodingException | IllegalStateException invalidBody) {
                LOG.warn("Python returned an invalid error body", invalidBody);
            }
            throw error;
        } catch (DecodingException | DataBufferLimitException ex) {
            LOG.error("Invalid Python AI response", ex);
            throw analysisError(HttpStatus.BAD_GATEWAY, "Invalid AI response", ex);
        } catch (WebClientRequestException ex) {
            LOG.error("Cannot reach Python AI service: {}", ex.getMessage());
            throw analysisError(HttpStatus.SERVICE_UNAVAILABLE, "Python AI service unavailable", ex);
        } catch (RuntimeException ex) {
            if (reactor.core.Exceptions.unwrap(ex) instanceof java.util.concurrent.TimeoutException) {
                LOG.warn("Python AI request timed out after {}", timeout);
                throw analysisError(HttpStatus.GATEWAY_TIMEOUT, "Python AI analysis timed out", ex);
            }
            throw ex;
        }
    }
}
