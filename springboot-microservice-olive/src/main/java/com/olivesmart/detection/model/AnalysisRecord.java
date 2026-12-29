package com.olivesmart.detection.model;

import jakarta.persistence.*;
import java.time.Instant;

@Entity
@Table(name = "analysis_records")
public class AnalysisRecord {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "analysis_type", nullable = false, length = 50)
    private String analysisType;

    @Column(name = "total_trees", nullable = false)
    private int totalTrees;

    @Column(name = "healthy_count", nullable = false)
    private int healthyCount;

    @Column(name = "stress_count", nullable = false)
    private int stressCount;

    @Column(name = "suspect_count", nullable = false)
    private int suspectCount;

    @Column(name = "uncertain_count", nullable = false)
    private int uncertainCount;

    @Column(name = "model_version", length = 120)
    private String modelVersion;

    @Column(name = "transport_mode", length = 40)
    private String transportMode;

    @Column(name = "created_at", nullable = false)
    private Instant createdAt = Instant.now();

    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }
    public String getAnalysisType() { return analysisType; }
    public void setAnalysisType(String analysisType) { this.analysisType = analysisType; }
    public int getTotalTrees() { return totalTrees; }
    public void setTotalTrees(int totalTrees) { this.totalTrees = totalTrees; }
    public int getHealthyCount() { return healthyCount; }
    public void setHealthyCount(int healthyCount) { this.healthyCount = healthyCount; }
    public int getStressCount() { return stressCount; }
    public void setStressCount(int stressCount) { this.stressCount = stressCount; }
    public int getSuspectCount() { return suspectCount; }
    public void setSuspectCount(int suspectCount) { this.suspectCount = suspectCount; }
    public int getUncertainCount() { return uncertainCount; }
    public void setUncertainCount(int uncertainCount) { this.uncertainCount = uncertainCount; }
    public String getModelVersion() { return modelVersion; }
    public void setModelVersion(String modelVersion) { this.modelVersion = modelVersion; }
    public String getTransportMode() { return transportMode; }
    public void setTransportMode(String transportMode) { this.transportMode = transportMode; }
    public Instant getCreatedAt() { return createdAt; }
    public void setCreatedAt(Instant createdAt) { this.createdAt = createdAt; }
}
