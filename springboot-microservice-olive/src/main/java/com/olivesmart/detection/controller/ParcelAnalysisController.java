package com.olivesmart.detection.controller;

import com.fasterxml.jackson.databind.JsonNode;
import com.olivesmart.detection.dto.ParcelAnalysisRequest;
import com.olivesmart.detection.dto.ParcelAnalysisResponse;
import com.olivesmart.detection.service.OliveDetectionService;
import org.springframework.http.ResponseEntity;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Contrôleur REST pour l'analyse des parcelles oléicoles
 * Répond directement au clic "6 points tracés — Analyser avec YOLO"
 */
@RestController
@RequestMapping("/api/v1/parcelles")
@CrossOrigin(origins = "*")
public class ParcelAnalysisController {

    private final OliveDetectionService detectionService;

    public ParcelAnalysisController(OliveDetectionService detectionService) {
        this.detectionService = detectionService;
    }

    @PostMapping("/analyser")
    public ResponseEntity<ParcelAnalysisResponse> analyserParcelle(@RequestBody ParcelAnalysisRequest request) {
        ParcelAnalysisResponse response = detectionService.analyzeParcel(request);
        return ResponseEntity.ok(response);
    }

    @PostMapping("/analyser-async")
    public ResponseEntity<Map<String, Object>> analyserParcelleAsync(@RequestBody ParcelAnalysisRequest request) {
        Map<String, Object> job = new LinkedHashMap<>(detectionService.submitAsyncParcel(request));
        job.put("pollUrl", "/api/v1/parcelles/jobs/" + job.get("jobId"));
        return ResponseEntity.status(HttpStatus.ACCEPTED).body(job);
    }

    @GetMapping("/jobs/{jobId}")
    public ResponseEntity<Map<String, Object>> getJobStatus(@PathVariable String jobId) {
        return ResponseEntity.ok(detectionService.getAsyncJob(jobId));
    }

    @GetMapping("/transport-status")
    public ResponseEntity<Map<String, Object>> getTransportStatus() {
        return ResponseEntity.ok(detectionService.transportStatus());
    }

    @PostMapping("/analyser-video")
    public ResponseEntity<ParcelAnalysisResponse> analyserVideoDrone(@RequestBody ParcelAnalysisRequest request) {
        throw new ResponseStatusException(HttpStatus.NOT_IMPLEMENTED,
                "Use the Python /api/v1/track-video-frame endpoint for drone tracking");
    }

    @GetMapping("/metriques-modele")
    public ResponseEntity<JsonNode> getModelMetrics() {
        return ResponseEntity.ok(detectionService.modelMetrics());
    }

    @ExceptionHandler(ResponseStatusException.class)
    public ProblemDetail analysisError(ResponseStatusException exception) {
        return exception.getBody();
    }
}
