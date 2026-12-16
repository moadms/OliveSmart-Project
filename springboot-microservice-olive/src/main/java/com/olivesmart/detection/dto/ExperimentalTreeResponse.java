package com.olivesmart.detection.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record ExperimentalTreeResponse(
        String analysisStatus,
        String label,
        Integer totalDetections,
        Integer imageWidth,
        Integer imageHeight,
        @JsonInclude(JsonInclude.Include.NON_NULL) Integer tiles,
        Long inferenceTimeMs,
        List<Detection> detections,
        ExperimentalTreeModel model,
        String warning) {

    public record Detection(Integer id, @JsonProperty("class_id") Integer classId,
                            @JsonProperty("class_name") String className, Double confidence,
                            Double x, Double y, Double w, Double h) {}
}
