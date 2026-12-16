package com.olivesmart.detection.controller;

import com.olivesmart.detection.dto.ExperimentalTreeModel;
import com.olivesmart.detection.dto.ExperimentalTreeRequest;
import com.olivesmart.detection.dto.ExperimentalTreeResponse;
import com.olivesmart.detection.service.OliveDetectionService;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.http.converter.HttpMessageNotReadableException;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

@RestController
@RequestMapping("/api/v1/experimental")
public class ExperimentalTreeController {
    private final OliveDetectionService detectionService;

    public ExperimentalTreeController(OliveDetectionService detectionService) {
        this.detectionService = detectionService;
    }

    @GetMapping("/tree-model")
    public ExperimentalTreeModel model() {
        return detectionService.experimentalTreeModel();
    }

    @PostMapping("/tree-detection")
    public ExperimentalTreeResponse detect(@RequestBody ExperimentalTreeRequest request) {
        return detectionService.detectExperimentalTrees(request);
    }

    @GetMapping("/olive-model")
    public ExperimentalTreeModel oliveModel() {
        return detectionService.experimentalOliveModel();
    }

    @PostMapping("/olive-detection")
    public ExperimentalTreeResponse detectOlives(@RequestBody ExperimentalTreeRequest request) {
        return detectionService.detectExperimentalOlives(request);
    }

    @GetMapping("/drone-v2-model")
    public ExperimentalTreeModel droneV2Model() {
        return detectionService.experimentalDroneV2Model();
    }

    @PostMapping("/drone-v2-detection")
    public ExperimentalTreeResponse detectDroneV2(@RequestBody ExperimentalTreeRequest request) {
        return detectionService.detectExperimentalDroneV2(request);
    }

    @ExceptionHandler(ResponseStatusException.class)
    public ProblemDetail analysisError(ResponseStatusException exception) {
        return exception.getBody();
    }

    @ExceptionHandler(HttpMessageNotReadableException.class)
    public ProblemDetail invalidRequest() {
        ProblemDetail error = ProblemDetail.forStatusAndDetail(HttpStatus.BAD_REQUEST,
                "Expected a JSON object with image_base64");
        error.setProperty("analysisStatus", "NOT_ANALYZED");
        return error;
    }
}
