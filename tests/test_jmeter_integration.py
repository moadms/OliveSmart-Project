"""Static + logic tests for the Apache JMeter load-testing integration."""
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JMETER_DIR = ROOT / "tests" / "jmeter"

_spec = importlib.util.spec_from_file_location("verify_sla", JMETER_DIR / "verify_sla.py")
verify_sla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify_sla)

JTL_HEADER = ["timeStamp", "elapsed", "label", "responseCode", "responseMessage",
              "threadName", "dataType", "success", "failureMessage"]


def _write_jtl(path: Path, rows: list[tuple[str, int, bool, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(JTL_HEADER)
        ts = 1_700_000_000_000
        for i, (label, elapsed, ok, code) in enumerate(rows):
            w.writerow([ts + i * 100, elapsed, label, code, "OK" if ok else "ERR",
                        "TG 1-1", "text", "true" if ok else "false", "" if ok else "assertion failed"])


class TestJMeterPlan(unittest.TestCase):
    def test_files_exist(self) -> None:
        for name in ("olivesmart_load_test.jmx", "verify_sla.py", "Dockerfile", "entrypoint.sh",
                     "payloads/parcel_polygon.json", "payloads/history_record.json",
                     "payloads/drone_sample_payload.json"):
            self.assertTrue((JMETER_DIR / name).exists(), name)

    def test_jmx_is_valid_xml_and_targets_real_routes(self) -> None:
        tree = ET.parse(JMETER_DIR / "olivesmart_load_test.jmx")
        paths = {e.text for e in tree.iter("stringProp") if e.get("name") == "HTTPSampler.path"}
        for route in ("/api/auth/login", "/api/v1/parcelles/historique/save", "/api/v1/parcelles/historique",
                      "/api/v1/parcelles/transport-status", "/api/v1/parcelles/analyser-async",
                      "/actuator/prometheus", "/health", "/api/v1/analyze-image"):
            self.assertIn(route, paths)
        groups = [e for e in tree.iter("ThreadGroup")]
        self.assertEqual(len(groups), 3)
        for g in groups:
            names = [p.get("name") for p in g if p.get("name") == "ThreadGroup.num_threads"]
            self.assertEqual(len(names), 1, "duplicate num_threads property")

    def test_routes_exist_in_backends(self) -> None:
        ctrl = (ROOT / "springboot-microservice-olive" / "src" / "main" / "java" / "com" / "olivesmart"
                / "detection" / "controller")
        java = "".join(p.read_text(encoding="utf-8") for p in ctrl.glob("*.java"))
        for frag in ('"/api/v1/parcelles"', '"/analyser-async"', '"/transport-status"',
                     '"/api/v1/parcelles/historique"', '"/save"', '"/jobs/{jobId}"'):
            self.assertIn(frag, java)
        server = (ROOT / "frontend-react" / "server.js").read_text(encoding="utf-8")
        self.assertIn("/api/auth/login", server)
        self.assertIn("'/api/v1/parcelles/historique', 'GET'", server)
        ai = (ROOT / "ai_engine_server.py").read_text(encoding="utf-8")
        self.assertIn('"/api/v1/analyze-image"', ai)

    def test_payloads_match_dtos(self) -> None:
        parcel = json.loads((JMETER_DIR / "payloads" / "parcel_polygon.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(parcel["vertices"]), 3)
        self.assertTrue(all({"lat", "lng"} <= set(v) for v in parcel["vertices"]))
        drone = json.loads((JMETER_DIR / "payloads" / "drone_sample_payload.json").read_text(encoding="utf-8"))
        self.assertTrue(drone["image_base64"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(drone["detector"], "standard")

    def test_ci_integrations(self) -> None:
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("jmeter:", compose)
        self.assertIn("- loadtest", compose)
        self.assertIn("Performance & SLA Load Tests (JMeter)", (ROOT / "Jenkinsfile").read_text(encoding="utf-8"))
        self.assertIn("jmeter-performance-report", (ROOT / "azure-pipelines.yml").read_text(encoding="utf-8"))
        self.assertIn("jmeter-maven-plugin",
                      (ROOT / "springboot-microservice-olive" / "pom.xml").read_text(encoding="utf-8"))


class TestVerifySla(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.jtl = Path(self.tmp.name) / "results.jtl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_pass_and_tier_split(self) -> None:
        rows = [("[Gateway] GET /x", 100 + i, True, "200") for i in range(20)]
        rows += [("[AI Inference] POST /api/v1/analyze-image", 4000, True, "200")] * 2
        _write_jtl(self.jtl, rows)
        rep = verify_sla.evaluate_jtl(self.jtl)
        self.assertTrue(rep["passed"], rep["violations"])
        self.assertEqual(rep["apiTier"]["samples"], 20)
        self.assertEqual(rep["aiInferenceTier"]["samples"], 2)
        self.assertEqual(verify_sla.main(["--jtl", str(self.jtl)]), 0)

    def test_fail_on_error_rate(self) -> None:
        rows = [("[Gateway] GET /x", 50, i % 5 != 0, "200" if i % 5 else "500") for i in range(20)]
        _write_jtl(self.jtl, rows)
        rep = verify_sla.evaluate_jtl(self.jtl)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["overall"]["errorRatePct"], 20.0)
        self.assertEqual(verify_sla.main(["--jtl", str(self.jtl)]), 1)

    def test_fail_on_latency_and_min_samples(self) -> None:
        _write_jtl(self.jtl, [("[Gateway] GET /x", 5000, True, "200")] * 3)
        rep = verify_sla.evaluate_jtl(self.jtl)
        self.assertEqual(len(rep["violations"]), 2)

    def test_percentile(self) -> None:
        self.assertEqual(verify_sla.percentile([10, 20, 30, 40, 50], 50), 30.0)
        self.assertEqual(verify_sla.percentile([], 95), 0.0)


if __name__ == "__main__":
    unittest.main()
