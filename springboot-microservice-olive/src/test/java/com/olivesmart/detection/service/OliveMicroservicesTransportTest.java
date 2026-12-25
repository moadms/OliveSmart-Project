package com.olivesmart.detection.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.detection.controller.ParcelAnalysisController;
import com.olivesmart.detection.dto.DetectedTreeDto;
import com.olivesmart.detection.dto.GpsPoint;
import com.olivesmart.detection.dto.ParcelAnalysisRequest;
import com.olivesmart.detection.dto.ParcelAnalysisResponse;
import com.olivesmart.detection.grpc.OliveGrpcClient;
import com.olivesmart.detection.messaging.OliveMessagingService;
import org.junit.jupiter.api.Test;
import org.springframework.amqp.core.QueueInformation;
import org.springframework.amqp.rabbit.core.RabbitAdmin;
import org.springframework.amqp.rabbit.core.RabbitTemplate;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.reactive.function.client.ClientResponse;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.server.ResponseStatusException;
import reactor.core.publisher.Mono;

import java.time.Duration;
import java.util.List;
import java.util.Map;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class OliveMicroservicesTransportTest {

    private static final ParcelAnalysisResponse SAMPLE_PARCEL = new ParcelAnalysisResponse(
            2, 2, 0, 0, 0, 0.91, 35L, 4.4,
            List.of(new DetectedTreeDto(1, "SAIN", 0.91, 4.4, 31.63, -7.96)),
            0, 2, 0, 30.4, "ready", "COMPLETE",
            Map.of("status", "COMPLETE", "provider", "Esri"),
            Map.of("version", "sat-sat_A_otd-yolo11s-766ee95eb151"),
            "proxy only"
    );

    @Test
    void parcelAnalysisPrefersGrpcWhenEnabledAndPublishesRabbitEvent() throws Exception {
        OliveGrpcClient grpc = mock(OliveGrpcClient.class);
        when(grpc.analyzeSatelliteParcel(any(), any(Duration.class))).thenReturn(SAMPLE_PARCEL);

        OliveMessagingService mq = mock(OliveMessagingService.class);
        WebClient.Builder unusedHttp = WebClient.builder().exchangeFunction(req ->
                Mono.error(new AssertionError("HTTP fallback should not run when gRPC succeeds")));

        OliveDetectionService service = new OliveDetectionService(
                unusedHttp, new RayCastingGeofenceService(), "http://unused:8000",
                grpc, mq, true, true);
        MockMvc mvc = MockMvcBuilders.standaloneSetup(new ParcelAnalysisController(service)).build();

        mvc.perform(post("/api/v1/parcelles/analyser")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[{\"lat\":31.63,\"lng\":-7.96}]}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.totalTrees").value(2))
                .andExpect(jsonPath("$.analysisStatus").value("COMPLETE"));

        verify(grpc).analyzeSatelliteParcel(any(), any(Duration.class));
        verify(mq).publishCompletionEvent("gRPC", SAMPLE_PARCEL);
    }

    @Test
    void grpcTransportFailureFallsBackToHttpWhileDomainFailureIsPreserved() throws Exception {
        OliveGrpcClient unreachable = mock(OliveGrpcClient.class);
        when(unreachable.analyzeSatelliteParcel(any(), any(Duration.class)))
                .thenThrow(new OliveGrpcClient.GrpcTransportUnavailableException("down", null));

        String okJson = "{\"totalTrees\":0,\"trees\":[],\"analysisStatus\":\"COMPLETE\","
                + "\"coverage\":{\"status\":\"COMPLETE\"},\"model\":{\"version\":\"http-fallback\"}}";
        WebClient.Builder okHttp = WebClient.builder().exchangeFunction(req -> Mono.just(
                ClientResponse.create(HttpStatus.OK, ExchangeStrategies.withDefaults())
                        .header("Content-Type", "application/json").body(okJson).build()));

        OliveDetectionService service = new OliveDetectionService(
                okHttp, new RayCastingGeofenceService(), "http://ai:8000",
                unreachable, null, true, true);
        MockMvc mvc = MockMvcBuilders.standaloneSetup(new ParcelAnalysisController(service)).build();

        mvc.perform(post("/api/v1/parcelles/analyser")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[{\"lat\":31.63,\"lng\":-7.96}]}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.model.version").value("http-fallback"));

        OliveGrpcClient domainFail = mock(OliveGrpcClient.class);
        ResponseStatusException coverageErr = new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY, "exceeds 7x7");
        coverageErr.getBody().setProperty("analysisStatus", "NOT_ANALYZED");
        when(domainFail.analyzeSatelliteParcel(any(), any(Duration.class))).thenThrow(coverageErr);

        OliveDetectionService strictService = new OliveDetectionService(
                okHttp, new RayCastingGeofenceService(), "http://ai:8000",
                domainFail, null, true, true);
        MockMvc strictMvc = MockMvcBuilders.standaloneSetup(new ParcelAnalysisController(strictService)).build();
        strictMvc.perform(post("/api/v1/parcelles/analyser")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[]}"))
                .andExpect(status().isUnprocessableEntity())
                .andExpect(jsonPath("$.detail").value("exceeds 7x7"));
    }

    @Test
    void asyncParcelEndpointSubmitsToRabbitMqAndReportsTransportStatus() throws Exception {
        OliveGrpcClient grpc = mock(OliveGrpcClient.class);
        when(grpc.probeHealth()).thenReturn(Map.of("enabled", true, "connected", true, "port", 50051));

        RabbitTemplate template = mock(RabbitTemplate.class);
        RabbitAdmin admin = mock(RabbitAdmin.class);
        when(admin.getQueueInfo(any())).thenReturn(new QueueInformation("satellite.parcel.q", 0, 1));

        OliveMessagingService mq = new OliveMessagingService(
                template, admin, new ObjectMapper(),
                "olive.analysis.exchange", "olive.satellite.parcel", "olive.analysis.completed",
                "localhost", 5672);

        WebClient.Builder healthHttp = WebClient.builder().exchangeFunction(req -> Mono.just(
                ClientResponse.create(HttpStatus.OK, ExchangeStrategies.withDefaults())
                        .header("Content-Type", "application/json").body("{\"status\":\"UP\"}").build()));

        OliveDetectionService service = new OliveDetectionService(
                healthHttp, new RayCastingGeofenceService(), "http://localhost:8000",
                grpc, mq, true, true);
        MockMvc mvc = MockMvcBuilders.standaloneSetup(new ParcelAnalysisController(service)).build();

        mvc.perform(get("/api/v1/parcelles/transport-status"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.preferredParcelTransport").value("gRPC"))
                .andExpect(jsonPath("$.grpc.connected").value(true))
                .andExpect(jsonPath("$.rabbitmq.connected").value(true));

        mvc.perform(post("/api/v1/parcelles/analyser-async")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[{\"lat\":31.63,\"lng\":-7.96}]}"))
                .andExpect(status().isAccepted())
                .andExpect(jsonPath("$.transport").value("RABBITMQ_AMQP"))
                .andExpect(jsonPath("$.status").value("PENDING"));

        mq.shutdown();
    }
}
