package com.olivesmart.detection.service;

import com.olivesmart.detection.controller.AnalysisHistoryController;
import com.olivesmart.detection.controller.ParcelAnalysisController;
import com.olivesmart.detection.dto.GpsPoint;
import com.olivesmart.detection.dto.ParcelAnalysisRequest;
import com.olivesmart.detection.dto.ParcelAnalysisResponse;
import com.olivesmart.detection.model.AnalysisRecord;
import com.olivesmart.detection.repository.AnalysisRecordRepository;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.reactive.function.client.WebClient;

import java.time.Instant;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

class OliveSmartCoverageTest {

    @Test
    void analysisHistoryControllerSavesAndListsRecords() throws Exception {
        AnalysisRecordRepository repo = mock(AnalysisRecordRepository.class);
        AnalysisRecord sample = new AnalysisRecord();
        sample.setId(1L);
        sample.setAnalysisType("DRONE_IMAGE");
        sample.setTotalTrees(32);
        sample.setHealthyCount(30);
        sample.setStressCount(2);
        sample.setSuspectCount(0);
        sample.setUncertainCount(1);
        sample.setModelVersion("Kaggle-V3");
        sample.setTransportMode("HTTP");
        sample.setCreatedAt(Instant.now());

        assertEquals(1L, sample.getId());
        assertEquals("DRONE_IMAGE", sample.getAnalysisType());
        assertEquals(32, sample.getTotalTrees());
        assertEquals(30, sample.getHealthyCount());
        assertEquals(2, sample.getStressCount());
        assertEquals(0, sample.getSuspectCount());
        assertEquals(1, sample.getUncertainCount());
        assertEquals("Kaggle-V3", sample.getModelVersion());
        assertEquals("HTTP", sample.getTransportMode());
        assertNotNull(sample.getCreatedAt());

        when(repo.findTop20ByOrderByCreatedAtDesc()).thenReturn(List.of(sample));
        when(repo.save(any(AnalysisRecord.class))).thenAnswer(inv -> inv.getArgument(0));

        MockMvc mvc = MockMvcBuilders.standaloneSetup(new AnalysisHistoryController(repo)).build();

        mvc.perform(get("/api/v1/parcelles/historique"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].analysisType").value("DRONE_IMAGE"))
                .andExpect(jsonPath("$[0].totalTrees").value(32));

        mvc.perform(post("/api/v1/parcelles/historique/save")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"analysisType\":\"SATELLITE_PARCEL\",\"totalTrees\":15,\"healthyCount\":\"12\",\"stressCount\":\"bad\",\"suspectCount\":null}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.analysisType").value("SATELLITE_PARCEL"))
                .andExpect(jsonPath("$.totalTrees").value(15))
                .andExpect(jsonPath("$.healthyCount").value(12))
                .andExpect(jsonPath("$.stressCount").value(0));
    }

    @Test
    void rayCastingGeofenceHandlesPolygonsAndEdgeCases() {
        RayCastingGeofenceService geofence = new RayCastingGeofenceService();
        assertTrue(geofence.isPointInsidePolygon(31.6, -7.9, null));
        assertTrue(geofence.isPointInsidePolygon(31.6, -7.9, List.of(new GpsPoint(31.0, -8.0))));

        List<GpsPoint> square = List.of(
                new GpsPoint(31.0, -8.0),
                new GpsPoint(31.0, -7.0),
                new GpsPoint(32.0, -7.0),
                new GpsPoint(32.0, -8.0)
        );
        assertTrue(geofence.isPointInsidePolygon(31.5, -7.5, square));
        assertFalse(geofence.isPointInsidePolygon(33.0, -7.5, square));
    }

    @Test
    void parcelControllerStatusAndVideoEndpointBehavior() throws Exception {
        OliveDetectionService service = new OliveDetectionService(
                WebClient.builder(), new RayCastingGeofenceService(), "http://127.0.0.1:1");
        MockMvc mvc = MockMvcBuilders.standaloneSetup(new ParcelAnalysisController(service)).build();

        mvc.perform(get("/api/v1/parcelles/transport-status"))
                .andExpect(status().isOk());

        mvc.perform(post("/api/v1/parcelles/analyser-video")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[]}"))
                .andExpect(status().isNotImplemented());

        ParcelAnalysisRequest req = new ParcelAnalysisRequest("P1", List.of(new GpsPoint(31.5, -7.5)), 0.5, "SATELLITE");
        assertNotNull(req.vertices());

        ParcelAnalysisResponse r8 = new ParcelAnalysisResponse(2, 2, 0, 0, 0.9, 12, 4.0, List.of());
        assertEquals(2, r8.totalTrees());
        ParcelAnalysisResponse r13 = new ParcelAnalysisResponse(2, 2, 0, 0, 0.9, 12, 4.0, List.of(), 0, 2, 0, 25.0, "READY");
        assertEquals("READY", r13.droneVideoStatus());
    }
}
