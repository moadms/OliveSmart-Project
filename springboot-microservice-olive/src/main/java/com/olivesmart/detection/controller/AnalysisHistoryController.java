package com.olivesmart.detection.controller;

import com.olivesmart.detection.model.AnalysisRecord;
import com.olivesmart.detection.repository.AnalysisRecordRepository;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.time.Instant;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/v1/parcelles/historique")
@CrossOrigin(origins = "*")
public class AnalysisHistoryController {

    private final AnalysisRecordRepository repository;

    public AnalysisHistoryController(AnalysisRecordRepository repository) {
        this.repository = repository;
    }

    @GetMapping
    public ResponseEntity<List<AnalysisRecord>> listHistory() {
        return ResponseEntity.ok(repository.findTop20ByOrderByCreatedAtDesc());
    }

    @PostMapping("/save")
    public ResponseEntity<AnalysisRecord> saveHistory(@RequestBody Map<String, Object> body) {
        AnalysisRecord rec = new AnalysisRecord();
        rec.setAnalysisType(String.valueOf(body.getOrDefault("analysisType", "DRONE_IMAGE")));
        rec.setTotalTrees(toInt(body.get("totalTrees")));
        rec.setHealthyCount(toInt(body.get("healthyCount")));
        rec.setStressCount(toInt(body.get("stressCount")));
        rec.setSuspectCount(toInt(body.get("suspectCount")));
        rec.setUncertainCount(toInt(body.get("uncertainCount")));
        rec.setModelVersion(String.valueOf(body.getOrDefault("modelVersion", "YOLOv8/YOLO11")));
        rec.setTransportMode(String.valueOf(body.getOrDefault("transportMode", "HTTP")));
        rec.setCreatedAt(Instant.now());
        return ResponseEntity.ok(repository.save(rec));
    }

    private int toInt(Object val) {
        if (val instanceof Number n) return n.intValue();
        try {
            return val != null ? Integer.parseInt(val.toString()) : 0;
        } catch (NumberFormatException e) {
            return 0;
        }
    }
}
