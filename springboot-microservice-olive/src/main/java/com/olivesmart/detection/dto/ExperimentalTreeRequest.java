package com.olivesmart.detection.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

public record ExperimentalTreeRequest(@JsonProperty("image_base64") String imageBase64) {}
