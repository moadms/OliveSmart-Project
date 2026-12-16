package com.olivesmart.detection.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.JsonNode;

public record ExperimentalTreeModel(
        String status,
        String domain,
        String version,
        String architecture,
        @JsonProperty("class_name") String className,
        @JsonProperty("class_is_verified_olive") Boolean classIsVerifiedOlive,
        @JsonProperty("weights_sha256") String weightsSha256,
        Inference inference,
        String source,
        @JsonProperty("deployment_scope") String deploymentScope,
        JsonNode validation,
        JsonNode test,
        @JsonProperty("count_MAE_per_image") JsonNode countMaePerImage,
        JsonNode dataset,
        @JsonProperty("false_positives_on_verified_negatives") JsonNode falsePositivesOnVerifiedNegatives,
        @JsonInclude(JsonInclude.Include.NON_NULL)
        @JsonProperty("publisher_negative_crops") JsonNode publisherNegativeCrops,
        @JsonInclude(JsonInclude.Include.NON_NULL)
        @JsonProperty("external_holdout") JsonNode externalHoldout,
        @JsonProperty("evaluation_protocol") String evaluationProtocol,
        String warning) {

    public record Inference(Integer imgsz, Double confidence, Double iou,
                            @JsonProperty("max_det") Integer maxDet,
                            @JsonInclude(JsonInclude.Include.NON_NULL) String mode,
                            @JsonInclude(JsonInclude.Include.NON_NULL)
                            @JsonProperty("tile_size") Integer tileSize,
                            @JsonInclude(JsonInclude.Include.NON_NULL)
                            @JsonProperty("tile_stride") Integer tileStride,
                            @JsonInclude(JsonInclude.Include.NON_NULL)
                            @JsonProperty("prediction_floor") Double predictionFloor) {}
}
