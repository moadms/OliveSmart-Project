package com.olivesmart.detection.repository;

import com.olivesmart.detection.model.AnalysisRecord;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;

public interface AnalysisRecordRepository extends JpaRepository<AnalysisRecord, Long> {
    List<AnalysisRecord> findTop20ByOrderByCreatedAtDesc();
}
