package com.olivesmart.detection.dto;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import java.util.List;

@JsonIgnoreProperties(ignoreUnknown = true)
public record ParcelAnalysisResponse(
    int totalTrees,
    int healthyCount,
    int stressCount,
    int suspectCount,
    int uncertainCount,
    double meanConfidence,
    long inferenceTimeMs,
    double meanCrownDiameterMeters,
    List<DetectedTreeDto> trees,
    int youngCount,
    int adultCount,
    int centenaryCount,
    double totalCanopyAreaM2,
    String droneVideoStatus,
    String analysisStatus,
    java.util.Map<String, Object> coverage,
    java.util.Map<String, Object> model,
    String healthWarning
) {
    // Constructeur rétro-compatible à 13 arguments
    public ParcelAnalysisResponse(
        int totalTrees,
        int healthyCount,
        int stressCount,
        int suspectCount,
        double meanConfidence,
        long inferenceTimeMs,
        double meanCrownDiameterMeters,
        List<DetectedTreeDto> trees,
        int youngCount,
        int adultCount,
        int centenaryCount,
        double totalCanopyAreaM2,
        String droneVideoStatus
    ) {
        this(
            totalTrees,
            healthyCount,
            stressCount,
            suspectCount,
            (int) (trees != null ? trees.stream().filter(t -> Boolean.TRUE.equals(t.isUncertain())).count() : 0),
            meanConfidence,
            inferenceTimeMs,
            meanCrownDiameterMeters,
            trees,
            youngCount,
            adultCount,
            centenaryCount,
            totalCanopyAreaM2,
            droneVideoStatus,
            null, null, null, null
        );
    }

    // Constructeur rétro-compatible à 8 arguments
    public ParcelAnalysisResponse(
        int totalTrees,
        int healthyCount,
        int stressCount,
        int suspectCount,
        double meanConfidence,
        long inferenceTimeMs,
        double meanCrownDiameterMeters,
        List<DetectedTreeDto> trees
    ) {
        this(
            totalTrees,
            healthyCount,
            stressCount,
            suspectCount,
            (int) (trees != null ? trees.stream().filter(t -> Boolean.TRUE.equals(t.isUncertain())).count() : 0),
            meanConfidence,
            inferenceTimeMs,
            meanCrownDiameterMeters,
            trees,
            (int) (trees != null ? trees.stream().filter(t -> "JEUNE".equalsIgnoreCase(t.ageCategory())).count() : 0),
            (int) (trees != null ? trees.stream().filter(t -> "ADULTE".equalsIgnoreCase(t.ageCategory())).count() : 0),
            (int) (trees != null ? trees.stream().filter(t -> "CENTENAIRE".equalsIgnoreCase(t.ageCategory())).count() : 0),
            trees != null ? Math.round(trees.stream().mapToDouble(DetectedTreeDto::crownAreaM2).sum() * 10.0) / 10.0 : 0.0,
            "PRÊT (YOLO11s + BoT-SORT Optical Flow)",
            null, null, null, null
        );
    }
}
