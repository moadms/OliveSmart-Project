package com.olivesmart.detection.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.detection.controller.ParcelAnalysisController;
import com.olivesmart.detection.dto.DetectedTreeDto;
import com.olivesmart.detection.dto.ExperimentalTreeModel;
import com.olivesmart.detection.dto.ExperimentalTreeRequest;
import com.olivesmart.detection.dto.ExperimentalTreeResponse;
import com.olivesmart.detection.dto.GpsPoint;
import com.olivesmart.detection.dto.ParcelAnalysisRequest;
import com.olivesmart.detection.dto.ParcelAnalysisResponse;
import com.olivesmart.detection.grpc.OliveGrpcClient;
import com.olivesmart.detection.grpc.v1.ModelMetricsRequest;
import com.olivesmart.detection.grpc.v1.ModelMetricsResponse;
import com.olivesmart.detection.grpc.v1.OliveInferenceServiceGrpc;
import com.olivesmart.detection.grpc.v1.SatelliteParcelRequest;
import com.olivesmart.detection.grpc.v1.SatelliteParcelResponse;
import com.olivesmart.detection.messaging.OliveMessagingService;
import com.olivesmart.detection.messaging.RabbitMqTopologyConfig;
import com.olivesmart.detection.model.AnalysisRecord;
import com.olivesmart.detection.repository.AnalysisRecordRepository;
import io.grpc.Server;
import io.grpc.Status;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import org.junit.jupiter.api.Test;
import org.springframework.amqp.core.Message;
import org.springframework.amqp.core.MessageProperties;
import org.springframework.amqp.core.QueueInformation;
import org.springframework.amqp.rabbit.connection.ConnectionFactory;
import org.springframework.amqp.rabbit.core.RabbitAdmin;
import org.springframework.amqp.rabbit.core.RabbitTemplate;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.reactive.function.client.ClientResponse;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import org.springframework.web.server.ResponseStatusException;
import reactor.core.publisher.Mono;

import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class OliveSmartExtendedCoverageTest {

    private final ObjectMapper objectMapper = new ObjectMapper();

    @Test
    void detectedTreeDtoCoversAllConstructorsAndHelpers() {
        DetectedTreeDto youngStress = new DetectedTreeDto(1L, "STRESS", 0.80, 2.0, 31.6, -8.0);
        assertEquals("JEUNE", youngStress.ageCategory());
        assertTrue(youngStress.pathologyRiskPercentage() > 25.0);

        DetectedTreeDto adultSuspect = new DetectedTreeDto(2L, "SUSPECT", 0.90, 4.0, 31.6, -8.0);
        assertEquals("ADULTE", adultSuspect.ageCategory());
        assertTrue(adultSuspect.pathologyRiskPercentage() > 85.0);

        DetectedTreeDto ancientSain = new DetectedTreeDto(3L, "SAIN", 0.95, 7.5, 31.6, -8.0);
        assertEquals("CENTENAIRE", ancientSain.ageCategory());
        assertTrue(ancientSain.pathologyRiskPercentage() < 10.0);

        DetectedTreeDto tenArg = new DetectedTreeDto(4L, "SAIN", 0.9, 5.0, 31.6, -8.0, 15, "ADULTE", 19.6, 2.5);
        assertFalse(tenArg.isUncertain());

        DetectedTreeDto sixteenArg = new DetectedTreeDto(
                5L, "SAIN", 0.9, 5.0, 31.6, -8.0, 15, "ADULTE", 19.6, 2.5,
                31.5, 31.7, -8.1, -7.9, 5.0, 5.0
        );
        assertEquals(31.5, sixteenArg.latMin());
    }

    @Test
    void rabbitMqTopologyConfigCreatesAllBeans() {
        RabbitMqTopologyConfig config = new RabbitMqTopologyConfig();
        ReflectionTestUtils.setField(config, "exchangeName", "olive.analysis.exchange");
        ReflectionTestUtils.setField(config, "dlxName", "olive.dlx");
        ReflectionTestUtils.setField(config, "dlqName", "dlq.errors");
        ReflectionTestUtils.setField(config, "satelliteRoutingKey", "olive.satellite.parcel");
        ReflectionTestUtils.setField(config, "droneImageRoutingKey", "olive.drone.image");
        ReflectionTestUtils.setField(config, "droneVideoRoutingKey", "olive.drone.video");
        ReflectionTestUtils.setField(config, "eventsRoutingKey", "olive.analysis.completed");
        ReflectionTestUtils.setField(config, "satelliteQueueName", "satellite.parcel.q");
        ReflectionTestUtils.setField(config, "droneImageQueueName", "drone.image.q");
        ReflectionTestUtils.setField(config, "droneVideoQueueName", "drone.video.q");
        ReflectionTestUtils.setField(config, "eventsQueueName", "analysis.events.q");

        assertNotNull(config.analysisExchange());
        assertNotNull(config.deadLetterExchange());
        assertNotNull(config.deadLetterQueue());
        assertNotNull(config.deadLetterBinding());
        assertNotNull(config.satelliteParcelQueue());
        assertNotNull(config.satelliteParcelBinding());
        assertNotNull(config.droneImageQueue());
        assertNotNull(config.droneImageBinding());
        assertNotNull(config.droneVideoQueue());
        assertNotNull(config.droneVideoBinding());
        assertNotNull(config.analysisEventsQueue());
        assertNotNull(config.analysisEventsBinding());

        var converter = config.jacksonAmqpConverter();
        assertNotNull(converter);
        ConnectionFactory cf = mock(ConnectionFactory.class);
        assertNotNull(config.oliveRabbitAdmin(cf));
        assertNotNull(config.oliveRabbitTemplate(cf, converter));
    }

    @Test
    void messagingServiceCoversRpcSuccessFailureEventsAndHealthProbe() throws Exception {
        RabbitTemplate rabbitTemplate = mock(RabbitTemplate.class);
        RabbitAdmin rabbitAdmin = mock(RabbitAdmin.class);

        OliveMessagingService service = new OliveMessagingService(
                rabbitTemplate, rabbitAdmin, objectMapper,
                "olive.analysis.exchange", "olive.satellite.parcel", "olive.analysis.completed",
                "localhost", 5672
        );

        ParcelAnalysisResponse okResponse = new ParcelAnalysisResponse(
                3, 2, 1, 0, 0.85, 45L, 4.2, List.of()
        );
        byte[] okBytes = objectMapper.writeValueAsBytes(okResponse);
        when(rabbitTemplate.sendAndReceive(anyString(), anyString(), any(Message.class)))
                .thenReturn(new Message(okBytes, new MessageProperties()))
                .thenReturn(new Message("{\"error\":\"Worker error\",\"analysisStatus\":\"NOT_ANALYZED\"}".getBytes(StandardCharsets.UTF_8), new MessageProperties()));

        ParcelAnalysisRequest req = new ParcelAnalysisRequest("p1", List.of(new GpsPoint(31.6, -8.0)), 0.25, "SATELLITE");
        Map<String, Object> job1 = service.submitSatelliteParcelAsync(req);
        String jobId1 = (String) job1.get("jobId");

        // Poll until async job completes
        Map<String, Object> status1 = null;
        for (int i = 0; i < 40; i++) {
            status1 = service.getJobStatus(jobId1);
            if (!"PENDING".equals(status1.get("status"))) {
                break;
            }
            Thread.sleep(25);
        }
        assertNotNull(status1);
        assertEquals("COMPLETE", status1.get("status"));

        Map<String, Object> job2 = service.submitSatelliteParcelAsync(req);
        String jobId2 = (String) job2.get("jobId");
        Map<String, Object> status2 = null;
        for (int i = 0; i < 40; i++) {
            status2 = service.getJobStatus(jobId2);
            if (!"PENDING".equals(status2.get("status"))) {
                break;
            }
            Thread.sleep(25);
        }
        assertNotNull(status2);
        assertEquals("FAILED", status2.get("status"));

        // Event publish failure is non-blocking
        doThrow(new RuntimeException("broker down")).when(rabbitTemplate).send(anyString(), anyString(), any(Message.class));
        assertDoesNotThrow(() -> service.publishCompletionEvent("RABBITMQ_AMQP", okResponse));

        // Probe health: connected and disconnected
        when(rabbitAdmin.getQueueInfo("satellite.parcel.q")).thenReturn(new QueueInformation("satellite.parcel.q", 2, 1));
        when(rabbitAdmin.getQueueInfo("drone.image.q")).thenReturn(null);
        Map<String, Object> healthOk = service.probeHealth();
        assertEquals(true, healthOk.get("connected"));

        when(rabbitAdmin.getQueueInfo(anyString())).thenThrow(new RuntimeException("amqp unreachable"));
        Map<String, Object> healthFail = service.probeHealth();
        assertEquals(false, healthFail.get("connected"));

        service.shutdown();
    }

    @Test
    void grpcClientCoversSuccessMetricsHealthAndErrorTranslation() throws Exception {
        AtomicReference<String> mode = new AtomicReference<>("OK");

        OliveInferenceServiceGrpc.OliveInferenceServiceImplBase fakeImpl =
                new OliveInferenceServiceGrpc.OliveInferenceServiceImplBase() {
                    @Override
                    public void analyzeSatelliteParcel(SatelliteParcelRequest request, StreamObserver<SatelliteParcelResponse> responseObserver) {
                        switch (mode.get()) {
                            case "OK" -> {
                                String json = "{\"totalTrees\":2,\"healthyCount\":2,\"stressCount\":0,\"suspectCount\":0,\"healthScore\":100.0,\"areaSquareMeters\":120.0,\"inferenceTimeMs\":15,\"trees\":[]}";
                                responseObserver.onNext(SatelliteParcelResponse.newBuilder().setPayloadJson(json).build());
                                responseObserver.onCompleted();
                            }
                            case "EMPTY" -> {
                                responseObserver.onNext(SatelliteParcelResponse.newBuilder().setPayloadJson("  ").build());
                                responseObserver.onCompleted();
                            }
                            case "BAD_JSON" -> {
                                responseObserver.onNext(SatelliteParcelResponse.newBuilder().setPayloadJson("{not-json").build());
                                responseObserver.onCompleted();
                            }
                            case "DEADLINE" -> responseObserver.onError(Status.DEADLINE_EXCEEDED.withDescription("timeout").asRuntimeException());
                            case "PRECONDITION" -> responseObserver.onError(Status.FAILED_PRECONDITION.withDescription("{\"error\":\"Too large\",\"code\":\"PARCEL_TOO_LARGE\",\"domain\":\"satellite\",\"coverage\":{\"ratio\":1.5}}").asRuntimeException());
                            case "INVALID" -> responseObserver.onError(Status.INVALID_ARGUMENT.withDescription("{\"error\":\"Bad polygon\"}").asRuntimeException());
                            case "MODEL_UNAVAILABLE" -> responseObserver.onError(Status.UNAVAILABLE.withDescription("{\"error\":\"No weights\",\"code\":\"MODEL_UNAVAILABLE\"}").asRuntimeException());
                            case "TRANSPORT_UNAVAILABLE" -> responseObserver.onError(Status.UNAVAILABLE.withDescription("channel down").asRuntimeException());
                            default -> responseObserver.onError(Status.INTERNAL.withDescription("internal err").asRuntimeException());
                        }
                    }

                    @Override
                    public void getModelMetrics(ModelMetricsRequest request, StreamObserver<ModelMetricsResponse> responseObserver) {
                        if ("METRICS_ERR".equals(mode.get())) {
                            responseObserver.onError(Status.INTERNAL.withDescription("metrics failed").asRuntimeException());
                            return;
                        }
                        String meta = "{\"satellite\":{\"version\":\"sat-v1\"},\"drone\":{\"version\":\"drone-v1\"}}";
                        responseObserver.onNext(ModelMetricsResponse.newBuilder().setMetadataJson(meta).build());
                        responseObserver.onCompleted();
                    }
                };

        Server server = NettyServerBuilder.forPort(0).addService(fakeImpl).build().start();
        OliveGrpcClient client = new OliveGrpcClient("localhost", server.getPort(), objectMapper);
        ParcelAnalysisRequest req = new ParcelAnalysisRequest(
                "p2",
                List.of(new GpsPoint(31.6, -8.0), new GpsPoint(31.61, -8.0), new GpsPoint(31.61, -7.99)),
                0.25,
                "SATELLITE"
        );

        try {
            ParcelAnalysisResponse ok = client.analyzeSatelliteParcel(req, Duration.ofSeconds(5));
            assertEquals(2, ok.totalTrees());

            JsonNode metrics = client.getModelMetrics(Duration.ofSeconds(5));
            assertEquals("sat-v1", metrics.path("satellite").path("version").asText());

            Map<String, Object> healthOk = client.probeHealth();
            assertEquals(true, healthOk.get("connected"));
            assertEquals("sat-v1", healthOk.get("satelliteModel"));

            mode.set("EMPTY");
            assertEquals(HttpStatus.BAD_GATEWAY, assertThrows(ResponseStatusException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5))).getStatusCode());

            mode.set("BAD_JSON");
            assertEquals(HttpStatus.BAD_GATEWAY, assertThrows(ResponseStatusException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5))).getStatusCode());

            mode.set("DEADLINE");
            assertEquals(HttpStatus.GATEWAY_TIMEOUT, assertThrows(ResponseStatusException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5))).getStatusCode());

            mode.set("PRECONDITION");
            ResponseStatusException preEx = assertThrows(ResponseStatusException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5)));
            assertEquals(HttpStatus.UNPROCESSABLE_ENTITY, preEx.getStatusCode());

            mode.set("INVALID");
            assertEquals(HttpStatus.BAD_REQUEST, assertThrows(ResponseStatusException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5))).getStatusCode());

            mode.set("MODEL_UNAVAILABLE");
            assertEquals(HttpStatus.SERVICE_UNAVAILABLE, assertThrows(ResponseStatusException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5))).getStatusCode());

            mode.set("TRANSPORT_UNAVAILABLE");
            assertThrows(OliveGrpcClient.GrpcTransportUnavailableException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5)));

            mode.set("INTERNAL");
            assertEquals(HttpStatus.BAD_GATEWAY, assertThrows(ResponseStatusException.class,
                    () -> client.analyzeSatelliteParcel(req, Duration.ofSeconds(5))).getStatusCode());

            mode.set("METRICS_ERR");
            Map<String, Object> healthFail = client.probeHealth();
            assertEquals(false, healthFail.get("connected"));
        } finally {
            client.shutdown();
            server.shutdownNow();
        }
    }

    @Test
    void parcelAnalysisControllerCoversAllEndpoints() throws Exception {
        OliveDetectionService detectionService = mock(OliveDetectionService.class);
        AnalysisRecordRepository historyRepo = mock(AnalysisRecordRepository.class);
        ParcelAnalysisController controller = new ParcelAnalysisController(detectionService);
        ReflectionTestUtils.setField(controller, "historyRepository", historyRepo);

        ParcelAnalysisResponse resp = new ParcelAnalysisResponse(
                4, 3, 1, 0, 0.88, 22L, 4.1, List.of()
        );
        when(detectionService.analyzeParcel(any())).thenReturn(resp);
        when(detectionService.submitAsyncParcel(any())).thenReturn(Map.of("jobId", "job-123", "status", "PENDING"));
        when(detectionService.getAsyncJob("job-123")).thenReturn(Map.of("jobId", "job-123", "status", "COMPLETE"));
        when(detectionService.modelMetrics()).thenReturn(objectMapper.readTree("{\"status\":\"ok\"}"));

        MockMvc mvc = MockMvcBuilders.standaloneSetup(controller).build();

        mvc.perform(post("/api/v1/parcelles/analyser")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[{\"lat\":31.6,\"lng\":-8.0}]}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.totalTrees").value(4));
        verify(historyRepo, times(1)).save(any(AnalysisRecord.class));

        mvc.perform(post("/api/v1/parcelles/analyser-async")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[{\"lat\":31.6,\"lng\":-8.0}]}"))
                .andExpect(status().isAccepted())
                .andExpect(jsonPath("$.pollUrl").value("/api/v1/parcelles/jobs/job-123"));

        mvc.perform(get("/api/v1/parcelles/jobs/job-123"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("COMPLETE"));

        mvc.perform(get("/api/v1/parcelles/metriques-modele"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("ok"));
    }

    @Test
    void parcelAnalysisControllerHandlesNullModelAndHistoryFailure() throws Exception {
        OliveDetectionService detectionService = mock(OliveDetectionService.class);
        AnalysisRecordRepository historyRepo = mock(AnalysisRecordRepository.class);
        ParcelAnalysisController controller = new ParcelAnalysisController(detectionService);
        ReflectionTestUtils.setField(controller, "historyRepository", historyRepo);

        ParcelAnalysisResponse respNoModel = new ParcelAnalysisResponse(
                2, 2, 0, 0, 0.90, 10L, 4.0, List.of()
        );
        when(detectionService.analyzeParcel(any())).thenReturn(respNoModel);
        doThrow(new RuntimeException("db locked")).when(historyRepo).save(any(AnalysisRecord.class));

        MockMvc mvc = MockMvcBuilders.standaloneSetup(controller).build();
        mvc.perform(post("/api/v1/parcelles/analyser")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[{\"lat\":31.6,\"lng\":-8.0}]}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.totalTrees").value(2));
    }

    @Test
    void oliveDetectionServiceCoversAsyncGrpcNoFallbackAndHttpErrorMapping() {
        AtomicReference<Mono<ClientResponse>> nextResponse = new AtomicReference<>();
        WebClient.Builder webClientBuilder = WebClient.builder()
                .exchangeFunction(req -> nextResponse.get());

        OliveGrpcClient grpc = mock(OliveGrpcClient.class);
        OliveMessagingService mq = mock(OliveMessagingService.class);

        OliveDetectionService noMqService = new OliveDetectionService(
                webClientBuilder, new RayCastingGeofenceService(), "http://localhost:8000", grpc, null, true, false);

        ParcelAnalysisRequest req = new ParcelAnalysisRequest(null, List.of(new GpsPoint(31.6, -8.0)), 0.25, null);
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, assertThrows(ResponseStatusException.class,
                () -> noMqService.submitAsyncParcel(req)).getStatusCode());
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, assertThrows(ResponseStatusException.class,
                () -> noMqService.getAsyncJob("j1")).getStatusCode());

        when(grpc.analyzeSatelliteParcel(any(), any()))
                .thenThrow(new OliveGrpcClient.GrpcTransportUnavailableException("down", new RuntimeException("offline")));
        when(grpc.getModelMetrics(any()))
                .thenThrow(new OliveGrpcClient.GrpcTransportUnavailableException("down", new RuntimeException("offline")));
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, assertThrows(ResponseStatusException.class,
                () -> noMqService.analyzeParcel(req)).getStatusCode());
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, assertThrows(ResponseStatusException.class,
                () -> noMqService.modelMetrics()).getStatusCode());

        OliveDetectionService fallbackService = new OliveDetectionService(
                webClientBuilder, new RayCastingGeofenceService(), "http://localhost:8000", grpc, mq, true, true);

        when(mq.getJobStatus("missing")).thenReturn(null);
        assertEquals(HttpStatus.NOT_FOUND, assertThrows(ResponseStatusException.class,
                () -> fallbackService.getAsyncJob("missing")).getStatusCode());
        when(mq.getJobStatus("ok")).thenReturn(Map.of("jobId", "ok", "status", "COMPLETE"));
        assertEquals("COMPLETE", fallbackService.getAsyncJob("ok").get("status"));

        nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.OK)
                .header("Content-Type", "application/json")
                .body("{\"satellite\":{\"version\":\"sat-v2\"}}")
                .build()));
        assertEquals("sat-v2", fallbackService.modelMetrics().path("satellite").path("version").asText());

        for (int[] pair : new int[][]{{400, 400}, {413, 413}, {415, 415}, {422, 422}, {503, 503}, {504, 504}, {500, 502}}) {
            nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.valueOf(pair[0]))
                    .header("Content-Type", "application/json")
                    .body("{\"error\":\"fail\",\"code\":\"ERR\",\"domain\":\"satellite\",\"coverage\":{\"zoom\":19}}")
                    .build()));
            assertEquals(pair[1], assertThrows(ResponseStatusException.class,
                    () -> fallbackService.modelMetrics()).getStatusCode().value());
        }

        nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.BAD_GATEWAY)
                .header("Content-Type", "application/json")
                .body("not-json")
                .build()));
        assertEquals(HttpStatus.BAD_GATEWAY, assertThrows(ResponseStatusException.class,
                () -> fallbackService.modelMetrics()).getStatusCode());

        nextResponse.set(Mono.error(new WebClientRequestException(
                new RuntimeException("refused"), org.springframework.http.HttpMethod.GET,
                URI.create("http://localhost:8000/api/v1/model-metrics"), new org.springframework.http.HttpHeaders())));
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, assertThrows(ResponseStatusException.class,
                () -> fallbackService.modelMetrics()).getStatusCode());

        nextResponse.set(Mono.error(new TimeoutException("slow")));
        assertEquals(HttpStatus.GATEWAY_TIMEOUT, assertThrows(ResponseStatusException.class,
                () -> fallbackService.modelMetrics()).getStatusCode());

        nextResponse.set(Mono.error(new IllegalStateException("unexpected")));
        assertThrows(IllegalStateException.class, () -> fallbackService.modelMetrics());
    }

    @Test
    void oliveDetectionServiceCoversExperimentalAndParcelContractBranches() throws Exception {
        AtomicReference<Mono<ClientResponse>> nextResponse = new AtomicReference<>();
        WebClient.Builder webClientBuilder = WebClient.builder()
                .exchangeFunction(req -> nextResponse.get());
        OliveDetectionService svc = new OliveDetectionService(
                webClientBuilder, new RayCastingGeofenceService(), "http://localhost:8000", null, null, false, false);

        // 1. analyzeParcel incomplete response branches
        String[] badParcels = {
                "{\"totalTrees\":0,\"healthyCount\":0,\"stressCount\":0,\"suspectCount\":0,\"meanConfidence\":0,\"inferenceTimeMs\":1,\"meanCrownDiameterMeters\":0,\"analysisStatus\":\"COMPLETE\",\"coverage\":{\"status\":\"COMPLETE\"},\"model\":{\"version\":\"v\"}}",
                "{\"totalTrees\":0,\"healthyCount\":0,\"stressCount\":0,\"suspectCount\":0,\"meanConfidence\":0,\"inferenceTimeMs\":1,\"meanCrownDiameterMeters\":0,\"trees\":[],\"analysisStatus\":\"PENDING\",\"coverage\":{\"status\":\"COMPLETE\"},\"model\":{\"version\":\"v\"}}",
                "{\"totalTrees\":0,\"healthyCount\":0,\"stressCount\":0,\"suspectCount\":0,\"meanConfidence\":0,\"inferenceTimeMs\":1,\"meanCrownDiameterMeters\":0,\"trees\":[],\"analysisStatus\":\"COMPLETE\",\"model\":{\"version\":\"v\"}}",
                "{\"totalTrees\":0,\"healthyCount\":0,\"stressCount\":0,\"suspectCount\":0,\"meanConfidence\":0,\"inferenceTimeMs\":1,\"meanCrownDiameterMeters\":0,\"trees\":[],\"analysisStatus\":\"COMPLETE\",\"coverage\":{\"status\":\"ERROR\"},\"model\":{\"version\":\"v\"}}",
                "{\"totalTrees\":0,\"healthyCount\":0,\"stressCount\":0,\"suspectCount\":0,\"meanConfidence\":0,\"inferenceTimeMs\":1,\"meanCrownDiameterMeters\":0,\"trees\":[],\"analysisStatus\":\"COMPLETE\",\"coverage\":{\"status\":\"COMPLETE\"}}"
        };
        ParcelAnalysisRequest parcelReq = new ParcelAnalysisRequest(null, List.of(new GpsPoint(31.6, -8.0)), null, null);
        for (String body : badParcels) {
            nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header("Content-Type", "application/json").body(body).build()));
            assertEquals(HttpStatus.BAD_GATEWAY, assertThrows(ResponseStatusException.class,
                    () -> svc.analyzeParcel(parcelReq)).getStatusCode());
        }

        // 2. Experimental request validation
        assertEquals(HttpStatus.BAD_REQUEST, assertThrows(ResponseStatusException.class,
                () -> svc.detectExperimentalTrees(null)).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, assertThrows(ResponseStatusException.class,
                () -> svc.detectExperimentalTrees(new ExperimentalTreeRequest(null))).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, assertThrows(ResponseStatusException.class,
                () -> svc.detectExperimentalTrees(new ExperimentalTreeRequest("  "))).getStatusCode());

        // 3. Valid DRONE_V2 model + detection
        String validSha = "a".repeat(64);
        String validDroneV2ModelJson = """
                {
                  "status":"EXPERIMENTAL",
                  "domain":"experimental_drone_v2",
                  "version":"v2-test",
                  "architecture":"yolo11s",
                  "weights_sha256":"%s",
                  "class_name":"Olive_Tree",
                  "class_is_verified_olive":false,
                  "deployment_scope":"experimental_drone_image",
                  "warning":"experimental only",
                  "dataset":{"independent":false},
                  "test":null,
                  "validation":{"F1":0.85},
                  "external_holdout":{
                    "source":"SPADE OC2, Zenodo record 21510492, CC BY 4.0",
                    "species_verified":false,
                    "independent_site_count":1,
                    "independent_flight_count":1,
                    "tiles":19,
                    "objects":482,
                    "verified_negative_scenes":0,
                    "tile1440":{"AP50":0.8,"F1":0.79}
                  },
                  "inference":{"imgsz":640,"confidence":0.25,"iou":0.45,"max_det":300,"mode":"tile1440","tile_size":1440,"tile_stride":1080,"prediction_floor":0.10}
                }
                """.formatted(validSha);
        nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.OK)
                .header("Content-Type", "application/json").body(validDroneV2ModelJson).build()));
        assertEquals("v2-test", svc.experimentalDroneV2Model().version());

        String validDetResp = """
                {
                  "analysisStatus":"EXPERIMENTAL_ONLY",
                  "label":"Olive_Tree",
                  "detections":[{"id":1,"class_id":0,"class_name":"Olive_Tree","confidence":0.8,"x":0.1,"y":0.1,"w":0.2,"h":0.2}],
                  "totalDetections":1,
                  "imageWidth":1000,
                  "imageHeight":800,
                  "tiles":4,
                  "inferenceTimeMs":25,
                  "warning":"experimental",
                  "model":%s
                }
                """.formatted(validDroneV2ModelJson);
        nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.OK)
                .header("Content-Type", "application/json").body(validDetResp).build()));
        assertEquals(1, svc.detectExperimentalDroneV2(new ExperimentalTreeRequest("abc")).totalDetections());

        // 4. Invalid model metadata mutations (cover validateExperimentalModel, validTiling, validExternalHoldout, unitInterval)
        String[] badModels = {
                validDroneV2ModelJson.replace("\"EXPERIMENTAL\"", "\"READY\""),
                validDroneV2ModelJson.replace("\"experimental_drone_v2\"", "\"wrong\""),
                validDroneV2ModelJson.replace("\"Olive_Tree\"", "\"Pine\""),
                validDroneV2ModelJson.replace("\"class_is_verified_olive\":false", "\"class_is_verified_olive\":true"),
                validDroneV2ModelJson.replace("\"experimental_drone_image\"", "\"prod\""),
                validDroneV2ModelJson.replace("\"v2-test\"", "\" \""),
                validDroneV2ModelJson.replace("\"yolo11s\"", "\"yolov8\""),
                validDroneV2ModelJson.replace(validSha, "short"),
                validDroneV2ModelJson.replace("\"experimental only\"", "\" \""),
                validDroneV2ModelJson.replace("{\"independent\":false}", "{\"independent\":true}"),
                validDroneV2ModelJson.replace("{\"independent\":false}", "{}"),
                validDroneV2ModelJson.replace("\"imgsz\":640", "\"imgsz\":16"),
                validDroneV2ModelJson.replace("\"confidence\":0.25", "\"confidence\":0.0"),
                validDroneV2ModelJson.replace("\"confidence\":0.25", "\"confidence\":1.5"),
                validDroneV2ModelJson.replace("\"iou\":0.45", "\"iou\":0.0"),
                validDroneV2ModelJson.replace("\"max_det\":300", "\"max_det\":0"),
                validDroneV2ModelJson.replace("\"tile1440\"", "\"tile960\""),
                validDroneV2ModelJson.replace("\"tile_size\":1440", "\"tile_size\":320"),
                validDroneV2ModelJson.replace("\"tile_stride\":1080", "\"tile_stride\":0"),
                validDroneV2ModelJson.replace("\"tile_stride\":1080", "\"tile_stride\":2000"),
                validDroneV2ModelJson.replace("\"prediction_floor\":0.10", "\"prediction_floor\":0.90"),
                validDroneV2ModelJson.replace("\"test\":null", "\"test\":{\"ok\":true}"),
                validDroneV2ModelJson.replace("\"F1\":0.85", "\"F1\":\"bad\""),
                validDroneV2ModelJson.replace("\"SPADE OC2, Zenodo record 21510492, CC BY 4.0\"", "\"other\""),
                validDroneV2ModelJson.replace("\"species_verified\":false", "\"species_verified\":true"),
                validDroneV2ModelJson.replace("\"independent_site_count\":1", "\"independent_site_count\":2"),
                validDroneV2ModelJson.replace("\"independent_flight_count\":1", "\"independent_flight_count\":2"),
                validDroneV2ModelJson.replace("\"tiles\":19", "\"tiles\":10"),
                validDroneV2ModelJson.replace("\"objects\":482", "\"objects\":10"),
                validDroneV2ModelJson.replace("\"verified_negative_scenes\":0", "\"verified_negative_scenes\":1"),
                validDroneV2ModelJson.replace("\"AP50\":0.8", "\"AP50\":\"bad\""),
                validDroneV2ModelJson.replace("\"F1\":0.79", "\"F1\":\"bad\"")
        };
        for (String bad : badModels) {
            nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header("Content-Type", "application/json").body(bad).build()));
            assertEquals(HttpStatus.BAD_GATEWAY, assertThrows(ResponseStatusException.class,
                    () -> svc.experimentalDroneV2Model()).getStatusCode());
        }

        // 5. Invalid detection response mutations
        String[] badDets = {
                validDetResp.replace("\"EXPERIMENTAL_ONLY\"", "\"PROD\""),
                validDetResp.replace("\"label\":\"Olive_Tree\"", "\"label\":\"Pine\""),
                validDetResp.replace("\"totalDetections\":1", "\"totalDetections\":2"),
                validDetResp.replace("\"imageWidth\":1000", "\"imageWidth\":0"),
                validDetResp.replace("\"imageHeight\":800", "\"imageHeight\":0"),
                validDetResp.replace("\"tiles\":4", "\"tiles\":0"),
                validDetResp.replace("\"inferenceTimeMs\":25", "\"inferenceTimeMs\":-1"),
                validDetResp.replace("\"warning\":\"experimental\"", "\"warning\":\"\""),
                validDetResp.replace("\"id\":1", "\"id\":0"),
                validDetResp.replace("\"class_id\":0", "\"class_id\":1"),
                validDetResp.replace("\"confidence\":0.8", "\"confidence\":0.1"),
                validDetResp.replace("\"x\":0.1", "\"x\":-0.1"),
                validDetResp.replace("\"y\":0.1", "\"y\":1.2"),
                validDetResp.replace("\"w\":0.2", "\"w\":0.0"),
                validDetResp.replace("\"h\":0.2", "\"h\":0.0"),
                validDetResp.replace("\"w\":0.2", "\"w\":0.95"),
                validDetResp.replace("\"h\":0.2", "\"h\":0.95")
        };
        for (String bad : badDets) {
            nextResponse.set(Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header("Content-Type", "application/json").body(bad).build()));
            assertEquals(HttpStatus.BAD_GATEWAY, assertThrows(ResponseStatusException.class,
                    () -> svc.detectExperimentalDroneV2(new ExperimentalTreeRequest("abc"))).getStatusCode());
        }

        // 6. Messaging pruneOldJobsIfNeeded (>50 jobs)
        RabbitTemplate rt = mock(RabbitTemplate.class);
        RabbitAdmin ra = mock(RabbitAdmin.class);
        OliveMessagingService mqSvc = new OliveMessagingService(
                rt, ra, objectMapper, "olive.analysis.exchange", "olive.satellite.parcel", "olive.analysis.completed", "localhost", 5672);
        try {
            for (int i = 0; i < 53; i++) {
                assertNotNull(mqSvc.submitSatelliteParcelAsync(parcelReq).get("jobId"));
            }
        } finally {
            mqSvc.shutdown();
        }
    }
}
