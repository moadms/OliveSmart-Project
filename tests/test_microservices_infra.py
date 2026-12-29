from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import grpc_ai_service
import rabbitmq_worker

ROOT = Path(__file__).resolve().parent.parent


class _FakeChannel:
    def __init__(self) -> None:
        self.exchanges: list[tuple[str, str, bool]] = []
        self.queues: list[tuple[str, bool, dict | None]] = []
        self.bindings: list[tuple[str, str, str]] = []

    def exchange_declare(self, exchange: str, exchange_type: str = "direct", durable: bool = True) -> None:
        self.exchanges.append((exchange, exchange_type, durable))

    def queue_declare(self, queue: str, durable: bool = True, arguments: dict | None = None) -> None:
        self.queues.append((queue, durable, arguments))

    def queue_bind(self, queue: str, exchange: str, routing_key: str) -> None:
        self.bindings.append((queue, exchange, routing_key))


class TestMicroservicesInfra(unittest.TestCase):
    def test_required_infra_files_exist(self) -> None:
        expected = [
            ROOT / "proto" / "olive_inference.proto",
            ROOT / "grpc_ai_service.py",
            ROOT / "rabbitmq_worker.py",
            ROOT / "Dockerfile.ai",
            ROOT / "frontend-react" / "Dockerfile",
            ROOT / "springboot-microservice-olive" / "Dockerfile",
            ROOT / "springboot-microservice-olive" / "src" / "main" / "resources" / "application-microservices.yml",
            ROOT / "docker-compose.yml",
            ROOT / "docker-compose.cicd.yml",
            ROOT / "jenkins" / "Dockerfile.jenkins",
            ROOT / "jenkins" / "plugins.txt",
            ROOT / "jenkins" / "casc.yaml",
            ROOT / "ngrok" / "ngrok.yml",
            ROOT / ".env.cicd.example",
            ROOT / "scripts" / "start_jenkins_ngrok.ps1",
            ROOT / "Jenkinsfile",
            ROOT / "azure-pipelines.yml",
            ROOT / "sonar-project.properties",
            ROOT / ".github" / "workflows" / "deploy-azure.yml",
        ]
        for path in expected:
            self.assertTrue(path.exists(), f"Missing infra file: {path}")

    def test_jenkins_and_ngrok_webhook_automation_config(self) -> None:
        jenkinsfile = (ROOT / "Jenkinsfile").read_text(encoding="utf-8")
        self.assertIn("githubPush()", jenkinsfile)
        self.assertIn("disableConcurrentBuilds()", jenkinsfile)

        cicd_compose = (ROOT / "docker-compose.cicd.yml").read_text(encoding="utf-8")
        self.assertIn("8081:8080", cicd_compose)
        self.assertNotIn('"8080:8080"', cicd_compose)
        self.assertIn("4040:4040", cicd_compose)

        ngrok_cfg = (ROOT / "ngrok" / "ngrok.yml").read_text(encoding="utf-8")
        self.assertIn("addr: jenkins:8080", ngrok_cfg)

        casc_cfg = (ROOT / "jenkins" / "casc.yaml").read_text(encoding="utf-8")
        self.assertIn("moadms/OliveSmart-Project.git", casc_cfg)
        self.assertIn("githubPush()", casc_cfg)
        self.assertIn("excludeClientIPFromCrumb: true", casc_cfg)

        plugins = (ROOT / "jenkins" / "plugins.txt").read_text(encoding="utf-8")
        for plugin in ("git", "github", "configuration-as-code", "job-dsl"):
            self.assertIn(plugin, plugins)

    def test_proto_and_compose_consistency(self) -> None:
        proto_text = (ROOT / "proto" / "olive_inference.proto").read_text(encoding="utf-8")
        for rpc_name in (
            "AnalyzeSatelliteParcel",
            "AnalyzeDroneImage",
            "StreamVideoTracking",
            "GetModelMetrics",
        ):
            self.assertIn(rpc_name, proto_text)

        compose_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        for service in ("rabbitmq:", "ai-engine:", "ai-worker:", "springboot-gateway:", "frontend-ui:"):
            self.assertIn(service, compose_text)
        self.assertIn("50051:50051", compose_text)
        self.assertIn("15672:15672", compose_text)

        jenkins_text = (ROOT / "Jenkinsfile").read_text(encoding="utf-8")
        for stage in (
            "Checkout",
            "Unit Tests - Frontend Node",
            "Unit Tests - Python AI Engine",
            "Build & Test - Spring Boot Maven",
            "Build Docker Images",
        ):
            self.assertIn(stage, jenkins_text)

        azure_text = (ROOT / "azure-pipelines.yml").read_text(encoding="utf-8")
        self.assertIn("trigger:", azure_text)
        self.assertIn("Validate_Build_And_Test", azure_text)
        self.assertIn("Deploy_Azure_VM", azure_text)
        self.assertIn("olive_inference.proto", azure_text)
        self.assertNotIn("\nruns-on:", azure_text)

        fe_html = (ROOT / "frontend-react" / "index.html").read_text(encoding="utf-8")
        gw_html = (
            ROOT / "springboot-microservice-olive" / "src" / "main" / "resources" / "static" / "index.html"
        ).read_text(encoding="utf-8")
        self.assertEqual(fe_html, gw_html, "frontend-react/index.html and Spring static/index.html drifted")

    def test_grpc_servicer_dispatches_binary_requests(self) -> None:
        servicer = grpc_ai_service.OliveInferenceServicer()

        with patch.object(
            grpc_ai_service,
            "analyze_satellite_polygon",
            return_value={
                "trees": [{"id": 1, "health": "SAIN"}, {"id": 2, "health": "STRESS"}],
                "coverage": {"provider": "Esri"},
            },
        ) as sat_mock:
            sat_res = servicer.analyze_satellite_parcel(
                [{"lat": 31.63, "lng": -7.96}], parcel_id="P-01"
            )
        sat_mock.assert_called_once_with([{"lat": 31.63, "lng": -7.96}])
        self.assertEqual(sat_res["parcel_id"], "P-01")
        self.assertEqual(sat_res["total_trees"], 2)
        self.assertEqual(sat_res["sain_count"], 1)
        self.assertEqual(sat_res["stress_count"], 1)

        with patch.object(
            grpc_ai_service,
            "analyze_drone_image",
            return_value={
                "trees": [{"id": 1, "health": "SAIN"}],
                "inferenceMs": 42.5,
                "modelVersion": "kaggle-v3",
            },
        ) as img_mock:
            img_res = servicer.analyze_drone_image_bytes(
                b"\x89PNG\r\n\x1a\n",
                roi_points=[[0.1, 0.1], [0.9, 0.9]],
                detector="kaggle_otd",
                request_id="REQ-7",
            )
        img_mock.assert_called_once()
        self.assertEqual(img_res["request_id"], "REQ-7")
        self.assertEqual(img_res["total_trees"], 1)
        self.assertEqual(img_res["model_version"], "kaggle-v3")

        with patch.object(
            grpc_ai_service.VIDEO_TRACKER_MANAGER,
            "track_frame",
            return_value={
                "inFrameCount": 3,
                "uniqueCount": 14,
                "tracks": [{"trackId": 1, "health": "SAIN"}],
                "inferenceMs": 18.0,
            },
        ):
            vid_res = servicer.track_video_frame_bytes("S1", b"frame-bytes", frame_index=9)
        self.assertEqual(vid_res["frame_index"], 9)
        self.assertEqual(vid_res["in_frame_count"], 3)
        self.assertEqual(vid_res["unique_tracks_total"], 14)

    def test_rabbitmq_topology_and_message_dispatch(self) -> None:
        ch = _FakeChannel()
        rabbitmq_worker.declare_topology(ch)

        exchange_names = {ex[0] for ex in ch.exchanges}
        self.assertIn(rabbitmq_worker.EXCHANGE_NAME, exchange_names)
        self.assertIn(rabbitmq_worker.DLX_NAME, exchange_names)

        queue_names = {q[0] for q in ch.queues}
        self.assertIn(rabbitmq_worker.DLQ_NAME, queue_names)
        self.assertIn(rabbitmq_worker.EVENTS_QUEUE, queue_names)
        for q_name in rabbitmq_worker.ROUTING_QUEUES.values():
            self.assertIn(q_name, queue_names)

        with patch.object(
            rabbitmq_worker,
            "analyze_satellite_polygon",
            return_value={"trees": [{"id": 1}], "coverage": {}},
        ):
            out = rabbitmq_worker.process_analysis_message(
                "olive.satellite.parcel",
                json.dumps({"vertices": [{"lat": 31.6, "lng": -7.9}]}).encode("utf-8"),
            )
        self.assertEqual(len(out["trees"]), 1)
        self.assertEqual(out["analysisStatus"], "COMPLETE")

        with self.assertRaises(ValueError):
            rabbitmq_worker.process_analysis_message("unknown.route", "{}")

    def test_java_and_root_proto_files_stay_in_sync_and_grpc_wire_roundtrip(self) -> None:
        root_proto = (ROOT / "proto" / "olive_inference.proto").read_text(encoding="utf-8")
        java_proto = (
            ROOT / "springboot-microservice-olive" / "src" / "main" / "proto" / "olive_inference.proto"
        ).read_text(encoding="utf-8")
        self.assertEqual(root_proto, java_proto)

        if not grpc_ai_service.grpc_available():
            self.skipTest("grpcio not installed")

        import grpc
        import olive_inference_pb2
        import olive_inference_pb2_grpc

        server = grpc_ai_service.start_grpc_server(port=0, max_workers=2, host="127.0.0.1")
        try:
            bound_port = server.bound_port
            with patch.object(
                grpc_ai_service,
                "analyze_satellite_polygon",
                return_value={
                    "trees": [
                        {
                            "id": 1,
                            "lat": 31.63,
                            "lng": -7.96,
                            "health": "SAIN",
                            "confidence": 0.92,
                            "crownDiameterMeters": 4.2,
                            "crownAreaM2": 13.8,
                            "ageCategory": "ADULTE",
                        }
                    ],
                    "coverage": {"status": "COMPLETE", "provider": "Esri"},
                },
            ):
                with grpc.insecure_channel(f"127.0.0.1:{bound_port}") as channel:
                    stub = olive_inference_pb2_grpc.OliveInferenceServiceStub(channel)
                    resp = stub.AnalyzeSatelliteParcel(
                        olive_inference_pb2.SatelliteParcelRequest(
                            parcel_id="P-WIRE",
                            vertices=[olive_inference_pb2.GeoPoint(lat=31.63, lng=-7.96)],
                        ),
                        timeout=5,
                    )
            self.assertEqual(resp.total_trees, 1)
            self.assertEqual(len(resp.trees), 1)
            payload = json.loads(resp.payload_json)
            self.assertEqual(payload["analysisStatus"], "COMPLETE")
            self.assertEqual(payload["trees"][0]["lat"], 31.63)
        finally:
            server.stop(1)


if __name__ == "__main__":
    unittest.main()
