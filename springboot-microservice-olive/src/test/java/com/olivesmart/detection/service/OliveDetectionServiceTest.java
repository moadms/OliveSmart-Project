package com.olivesmart.detection.service;

import com.olivesmart.detection.controller.ParcelAnalysisController;
import com.olivesmart.detection.controller.ExperimentalTreeController;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.reactive.function.client.ClientResponse;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import reactor.core.publisher.Mono;

import java.net.ConnectException;
import java.util.List;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

class OliveDetectionServiceTest {
    private MockMvc api(HttpStatus status, String body) {
        WebClient.Builder builder = WebClient.builder().exchangeFunction(request ->
                Mono.just(ClientResponse.create(status, org.springframework.web.reactive.function.client.ExchangeStrategies.withDefaults())
                        .header("Content-Type", "application/json").body(body).build()));
        return api(builder);
    }

    private MockMvc api(WebClient.Builder builder) {
        OliveDetectionService service = new OliveDetectionService(builder, new RayCastingGeofenceService(), "http://unused");
        return MockMvcBuilders.standaloneSetup(new ParcelAnalysisController(service),
                new ExperimentalTreeController(service)).build();
    }

    @Test
    void offlinePythonReturnsServiceUnavailable() throws Exception {
        WebClient.Builder offline = WebClient.builder().exchangeFunction(request -> Mono.error(
                new WebClientRequestException(new ConnectException("Connection refused"),
                        HttpMethod.POST, request.url(), HttpHeaders.EMPTY)));
        api(offline).perform(post("/api/v1/parcelles/analyser")
                        .contentType(MediaType.APPLICATION_JSON).content("{\"vertices\":[]}"))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("Python AI service unavailable"));
    }

    @Test
    void aiFailureIsNotASynthetic200EvenForLegacyDemoRequest() throws Exception {
        api(HttpStatus.SERVICE_UNAVAILABLE, "{\"error\":\"weights missing\"}")
                .perform(post("/api/v1/parcelles/analyser").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[],\"modelType\":\"PROF_EXACT_9\"}"))
                .andExpect(status().isServiceUnavailable());
    }

    @Test
    void unavailableModelPreservesActionableCause() throws Exception {
        api(HttpStatus.SERVICE_UNAVAILABLE,
                "{\"error\":\"satellite checkpoint missing\",\"code\":\"MODEL_UNAVAILABLE\",\"domain\":\"satellite\"}")
                .perform(post("/api/v1/parcelles/analyser").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"vertices\":[]}"))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("satellite checkpoint missing"))
                .andExpect(jsonPath("$.code").value("MODEL_UNAVAILABLE"))
                .andExpect(jsonPath("$.domain").value("satellite"))
                .andExpect(jsonPath("$.analysisStatus").value("NOT_ANALYZED"));
    }

    @Test
    void uncoveredParcelPreservesErrorStatus() throws Exception {
        api(HttpStatus.UNPROCESSABLE_ENTITY, "{\"error\":\"exceeds 7x7\",\"coverage\":{\"status\":\"NOT_ANALYZED\",\"columns\":8}}")
                .perform(post("/api/v1/parcelles/analyser").contentType(MediaType.APPLICATION_JSON).content("{\"vertices\":[]}"))
                .andExpect(status().isUnprocessableEntity())
                .andExpect(jsonPath("$.coverage.columns").value(8))
                .andExpect(jsonPath("$.detail").value("exceeds 7x7"));
    }

    @Test
    void completeZeroDetectionsIsNotAnUnavailableAnalysis() throws Exception {
        api(HttpStatus.OK, "{\"totalTrees\":0,\"trees\":[],\"analysisStatus\":\"COMPLETE\","
                + "\"coverage\":{\"status\":\"COMPLETE\",\"columns\":2,\"rows\":3},"
                + "\"model\":{\"version\":\"test\"},\"healthWarning\":\"proxy, not diagnosis\"}")
                .perform(post("/api/v1/parcelles/analyser").contentType(MediaType.APPLICATION_JSON).content("{\"vertices\":[]}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.analysisStatus").value("COMPLETE"))
                .andExpect(jsonPath("$.coverage.columns").value(2))
                .andExpect(jsonPath("$.model.version").value("test"));
    }

    @Test
    void legacyOrEmptySuccessResponseIsRejected() throws Exception {
        api(HttpStatus.OK, "{\"totalTrees\":0,\"trees\":[]}")
                .perform(post("/api/v1/parcelles/analyser").contentType(MediaType.APPLICATION_JSON).content("{\"vertices\":[]}"))
                .andExpect(status().isBadGateway());
    }

    private String experimentalModel() {
        return """
                {"status":"EXPERIMENTAL","domain":"experimental_tree","version":"fixture",
                 "architecture":"yolo11n","class_name":"tree","class_is_verified_olive":false,
                 "weights_sha256":"%s","deployment_scope":"experimental_drone_image",
                 "inference":{"imgsz":640,"confidence":0.4,"iou":0.5,"max_det":3000},
                 "dataset":{"independent":false,"splits":{"test":{"images":3,"groups":1}}},
                 "test":{"AP50":0.8,"mAP50-95":0.6,"count_MAE":0.5},
                 "warning":"Fixture, species and health not verified."}
                """.formatted("a".repeat(64));
    }

    private String experimentalResult() {
        return """
                {"analysisStatus":"EXPERIMENTAL_ONLY","label":"tree","totalDetections":1,
                 "imageWidth":640,"imageHeight":480,"inferenceTimeMs":42,
                 "detections":[{"id":1,"class_id":0,"class_name":"tree","confidence":0.8,
                                "x":0.1,"y":0.2,"w":0.2,"h":0.3}],
                 "model":%s,"warning":"Not an olive count or health result."}
                """.formatted(experimentalModel());
    }

    @Test
    void experimentalModelMetadataRetainsItsRealEvaluationAndScope() throws Exception {
        api(HttpStatus.OK, experimentalModel()).perform(get("/api/v1/experimental/tree-model"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.class_name").value("tree"))
                .andExpect(jsonPath("$.class_is_verified_olive").value(false))
                .andExpect(jsonPath("$.inference.confidence").value(0.4))
                .andExpect(jsonPath("$.test.AP50").value(0.8))
                .andExpect(jsonPath("$.dataset.splits.test.groups").value(1));
    }

    @Test
    void experimentalImageResultNeverBecomesAnOliveOrHealthAnalysis() throws Exception {
        api(HttpStatus.OK, experimentalResult())
                .perform(post("/api/v1/experimental/tree-detection").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"image_base64\":\"fixture\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.analysisStatus").value("EXPERIMENTAL_ONLY"))
                .andExpect(jsonPath("$.label").value("tree"))
                .andExpect(jsonPath("$.detections[0].class_name").value("tree"))
                .andExpect(jsonPath("$.totalTrees").doesNotExist())
                .andExpect(jsonPath("$.healthyCount").doesNotExist());
    }

    @Test
    void experimentalContractRejectsSpeciesPromotionMismatchedCountsAndInvalidBoxes() throws Exception {
        for (String invalid : List.of(
                experimentalResult().replace("\"class_is_verified_olive\":false", "\"class_is_verified_olive\":true"),
                experimentalResult().replace("\"totalDetections\":1", "\"totalDetections\":2"),
                experimentalResult().replace("\"class_name\":\"tree\"", "\"class_name\":\"Olive_Tree\""),
                experimentalResult().replace("\"w\":0.2", "\"w\":2.0"),
                "{")) {
            api(HttpStatus.OK, invalid)
                    .perform(post("/api/v1/experimental/tree-detection").contentType(MediaType.APPLICATION_JSON)
                            .content("{\"image_base64\":\"fixture\"}"))
                    .andExpect(status().isBadGateway())
                    .andExpect(jsonPath("$.analysisStatus").value("NOT_ANALYZED"));
        }
    }

    @Test
    void experimentalInvalidInputReturns400() throws Exception {
        for (String invalid : List.of("{}", "[]", "{\"image_base64\":\" \"}")) {
            api(HttpStatus.OK, experimentalResult())
                    .perform(post("/api/v1/experimental/tree-detection").contentType(MediaType.APPLICATION_JSON)
                            .content(invalid))
                    .andExpect(status().isBadRequest())
                    .andExpect(jsonPath("$.analysisStatus").value("NOT_ANALYZED"));
        }
    }

    @Test
    void experimentalUpstreamFailureRetainsStatusAndModelCause() throws Exception {
        for (HttpStatus failure : List.of(HttpStatus.SERVICE_UNAVAILABLE, HttpStatus.GATEWAY_TIMEOUT)) {
            api(failure, "{\"error\":\"experimental model unavailable\",\"code\":\"MODEL_UNAVAILABLE\",\"domain\":\"experimental_tree\"}")
                    .perform(get("/api/v1/experimental/tree-model"))
                    .andExpect(status().is(failure.value()))
                    .andExpect(jsonPath("$.detail").value("experimental model unavailable"))
                    .andExpect(jsonPath("$.code").value("MODEL_UNAVAILABLE"))
                    .andExpect(jsonPath("$.domain").value("experimental_tree"))
                    .andExpect(jsonPath("$.analysisStatus").value("NOT_ANALYZED"));
        }
    }

    private String oliveModel() {
        return """
                {"status":"EXPERIMENTAL","domain":"experimental_olive","version":"meknes-fixture",
                 "architecture":"yolo11n","class_name":"Olive_Tree","class_is_verified_olive":false,
                 "weights_sha256":"%s","deployment_scope":"experimental_drone_image",
                 "inference":{"mode":"tile960","tile_size":960,"tile_stride":720,"imgsz":640,
                              "prediction_floor":0.001,"confidence":0.75,"iou":0.5,"max_det":3000},
                 "dataset":{"independent":false,"splits":{"val":{"images":3,"boxes":359,"groups":1}}},
                 "validation":{"AP50":0.9,"F1":0.87,"count_MAE":9.7},"test":null,
                 "publisher_negative_crops":{"crops":2,"false_positives":0},
                 "warning":"One farm; no independent test."}
                """.formatted("b".repeat(64));
    }

    private String oliveResult() {
        return """
                {"analysisStatus":"EXPERIMENTAL_ONLY","label":"Olive_Tree","totalDetections":1,
                 "imageWidth":5472,"imageHeight":3648,"tiles":40,"inferenceTimeMs":9000,
                 "detections":[{"id":1,"class_id":0,"class_name":"Olive_Tree","confidence":0.9,
                                "x":0.1,"y":0.2,"w":0.02,"h":0.03}],
                 "model":%s,"warning":"Within-farm validation only."}
                """.formatted(oliveModel());
    }

    private String droneV2Model() {
        return """
                {"status":"EXPERIMENTAL","domain":"experimental_drone_v2","version":"kaggle-v3-fixture",
                 "architecture":"yolo11n","class_name":"Olive_Tree","class_is_verified_olive":false,
                 "weights_sha256":"%s","deployment_scope":"experimental_drone_image",
                 "inference":{"mode":"tile1440","tile_size":1440,"tile_stride":1080,"imgsz":640,
                              "prediction_floor":0.001,"confidence":0.65,"iou":0.5,"max_det":3000},
                 "dataset":{"independent":false,"splits":{"val":{"images":3,"boxes":359,"groups":1}}},
                 "validation":{"AP50":0.94,"F1":0.90,"count_MAE":3.67},"test":null,
                 "external_holdout":{"source":"SPADE OC2, Zenodo record 21510492, CC BY 4.0",
                    "species_verified":false,"independent_site_count":1,"independent_flight_count":1,
                    "tiles":19,"objects":482,"verified_negative_scenes":0,
                    "tile1440":{"AP50":0.01,"F1":0.0}},"warning":"Experimental; external result is weak."}
                """.formatted("c".repeat(64));
    }

    private String droneV2Result() {
        return """
                {"analysisStatus":"EXPERIMENTAL_ONLY","label":"Olive_Tree","totalDetections":1,
                 "imageWidth":5472,"imageHeight":3648,"tiles":25,"inferenceTimeMs":12000,
                 "detections":[{"id":1,"class_id":0,"class_name":"Olive_Tree","confidence":0.8,
                                "x":0.1,"y":0.2,"w":0.02,"h":0.03}],
                 "model":%s,"warning":"Experimental v2; independent generalization not established."}
                """.formatted(droneV2Model());
    }

    @Test
    void meknesOliveLaneExposesTilingAndWithinFarmEvidence() throws Exception {
        api(HttpStatus.OK, oliveModel()).perform(get("/api/v1/experimental/olive-model"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.class_name").value("Olive_Tree"))
                .andExpect(jsonPath("$.inference.tile_size").value(960))
                .andExpect(jsonPath("$.inference.tile_stride").value(720))
                .andExpect(jsonPath("$.publisher_negative_crops.false_positives").value(0))
                .andExpect(jsonPath("$.dataset.independent").value(false));
        api(HttpStatus.OK, oliveResult())
                .perform(post("/api/v1/experimental/olive-detection").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"image_base64\":\"fixture\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.label").value("Olive_Tree"))
                .andExpect(jsonPath("$.tiles").value(40))
                .andExpect(jsonPath("$.detections[0].class_name").value("Olive_Tree"))
                .andExpect(jsonPath("$.healthyCount").doesNotExist());
        api(HttpStatus.OK, experimentalModel()).perform(get("/api/v1/experimental/tree-model"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.inference.tile_size").doesNotExist())
                .andExpect(jsonPath("$.publisher_negative_crops").doesNotExist());
    }

    @Test
    void meknesOliveLaneRejectsUnevaluatedInferenceOrMixedLanes() throws Exception {
        for (String invalid : List.of(
                oliveResult().replace("\"mode\":\"tile960\"", "\"mode\":\"full\""),
                oliveResult().replace("\"tile_stride\":720", "\"tile_stride\":1200"),
                oliveResult().replace("\"test\":null", "\"test\":{\"AP50\":0.9}"),
                oliveResult().replace("\"tiles\":40,", ""),
                oliveResult().replace("\"class_name\":\"Olive_Tree\",\"confidence\"", "\"class_name\":\"tree\",\"confidence\""),
                oliveResult().replace("\"domain\":\"experimental_olive\"", "\"domain\":\"experimental_tree\""),
                experimentalResult())) {
            api(HttpStatus.OK, invalid)
                    .perform(post("/api/v1/experimental/olive-detection").contentType(MediaType.APPLICATION_JSON)
                            .content("{\"image_base64\":\"fixture\"}"))
                    .andExpect(status().isBadGateway())
                    .andExpect(jsonPath("$.analysisStatus").value("NOT_ANALYZED"));
        }
        api(HttpStatus.OK, oliveResult())
                .perform(post("/api/v1/experimental/tree-detection").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"image_base64\":\"fixture\"}"))
                .andExpect(status().isBadGateway());
        api(HttpStatus.SERVICE_UNAVAILABLE,
                "{\"error\":\"olive checkpoint missing\",\"code\":\"MODEL_UNAVAILABLE\",\"domain\":\"experimental_olive\"}")
                .perform(get("/api/v1/experimental/olive-model"))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.domain").value("experimental_olive"));
    }

    @Test
    void droneV2LaneExposesFrozenTilingAndWeakExternalHoldoutWithoutReplacingOtherLanes() throws Exception {
        api(HttpStatus.OK, droneV2Model()).perform(get("/api/v1/experimental/drone-v2-model"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.domain").value("experimental_drone_v2"))
                .andExpect(jsonPath("$.inference.mode").value("tile1440"))
                .andExpect(jsonPath("$.inference.tile_size").value(1440))
                .andExpect(jsonPath("$.external_holdout.tiles").value(19))
                .andExpect(jsonPath("$.external_holdout.tile1440.F1").value(0.0))
                .andExpect(jsonPath("$.dataset.independent").value(false));
        api(HttpStatus.OK, droneV2Result())
                .perform(post("/api/v1/experimental/drone-v2-detection").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"image_base64\":\"fixture\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.label").value("Olive_Tree"))
                .andExpect(jsonPath("$.tiles").value(25))
                .andExpect(jsonPath("$.model.domain").value("experimental_drone_v2"));
        for (String invalid : List.of(
                droneV2Result().replace("\"mode\":\"tile1440\"", "\"mode\":\"tile960\""),
                droneV2Result().replace("\"species_verified\":false", "\"species_verified\":true"),
                droneV2Result().replace("\"verified_negative_scenes\":0", "\"verified_negative_scenes\":1"),
                droneV2Result().replace("\"domain\":\"experimental_drone_v2\"", "\"domain\":\"experimental_olive\""))) {
            api(HttpStatus.OK, invalid)
                    .perform(post("/api/v1/experimental/drone-v2-detection").contentType(MediaType.APPLICATION_JSON)
                            .content("{\"image_base64\":\"fixture\"}"))
                    .andExpect(status().isBadGateway())
                    .andExpect(jsonPath("$.analysisStatus").value("NOT_ANALYZED"));
        }
    }
}
