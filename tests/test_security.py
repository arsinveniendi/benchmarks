"""Focused security unit tests for sandbox isolation, providers, graders, extractors, CLI, and reports."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from liquidbench.specs import LiquidClass, RobotPlatform, WellSample
from liquidbench.extract import _MAX_RESPONSE_BYTES, extract_csv, extract_json, extract_python
from liquidbench.graders import grade_response
from liquidbench.graders.common import audit_transfer_trace
from liquidbench.graders.venus_grader import _MAX_VENUS_CSV_ROWS, grade_venus_csv
from liquidbench.runner.cli import build_parser, main as cli_main
from liquidbench.runner.inspect_adapter import task_spec_to_sample
from liquidbench.runner.providers import (
    AnthropicProvider,
    GeminiProvider,
    OpenAIProvider,
    create_provider,
)
from liquidbench.runner.report import _sanitize_filename, aggregate_report, render_markdown_report
from liquidbench.sandbox import run_in_sandbox
from liquidbench.schema import (
    Difficulty,
    ExpectedWellState,
    FailureCode,
    GradingResult,
    RunRecord,
    TargetAPI,
    TaskSpec,
    Track,
    TransferEvent,
    TransferTrace,
)


def test_sandbox_refuses_trace_symlink_follow(tmp_path: Path) -> None:
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("TOP_SECRET_HOST_DATA", encoding="utf-8")

    runner = (
        "import os, sys\n"
        f"os.symlink({str(secret_file)!r}, sys.argv[1])\n"
    )
    res = run_in_sandbox(
        runner,
        files={},
        args=["_trace.json"],
        trace_filename="_trace.json",
    )
    assert res.trace_text is None
    assert res.sandbox_violation is True


def test_sandbox_hides_prelude_globals() -> None:
    runner = (
        "import __main__\n"
        "leaked = [k for k in vars(__main__) if k.startswith('_lb_')]\n"
        "assert not leaked, f'Leaked prelude globals: {leaked}'\n"
        "print('CLEAN_GLOBALS')\n"
    )
    res = run_in_sandbox(runner, files={})
    assert res.exit_code == 0, res.stderr
    assert "CLEAN_GLOBALS" in res.stdout


def test_sandbox_caps_large_stdout() -> None:
    runner = "import sys\nsys.stdout.write('A' * 1_500_000)\n"
    res = run_in_sandbox(runner, files={})
    assert res.exit_code == 0
    assert "earlier bytes trimmed" in res.stdout
    assert len(res.stdout) < 1_050_000


def test_opentrons_split_vols_rejects_nonfinite_and_huge_volumes() -> None:
    samples = [
        WellSample(well_id="A1", sample_id="S1", measured_conc_ug_ml=150.0, available_vol_ul=200.0)
    ]
    task = TaskSpec(
        task_id="SEC_OT_SPLIT",
        track=Track.TRACK1_SYNTHESIS,
        platform=RobotPlatform.OPENTRONS_FLEX,
        target_api=TargetAPI.OPENTRONS,
        prompt="Transfer sample.",
        samples=samples,
        expected_wells=[
            ExpectedWellState(sample_id="S1", source_well="A1", dest_well="A1", target_vol_ul=50.0),
        ],
    )
    for bad_vol in ("float('inf')", "float('nan')", "-5.0", "0.0", "1e9"):
        script = f"""
from opentrons import protocol_api

def run(protocol: protocol_api.ProtocolContext):
    tips = protocol.load_labware("opentrons_flex_96_tiprack_200ul", "A1", label="tips")
    src = protocol.load_labware("corning_96_wellplate_360ul_flat", "B1", label="src_plate")
    dst = protocol.load_labware("corning_96_wellplate_360ul_flat", "C1", label="dest_plate")
    protocol.load_trash_bin("A3")
    pip = protocol.load_instrument("flex_1channel_1000", "left", tip_racks=[tips])
    pip.transfer({bad_vol}, src["A1"], dst["A1"])
"""
        res = grade_response(task, f"```python\n{script}\n```")
        assert not res.passed
        assert FailureCode.TIMEOUT not in res.failure_codes


def test_opentrons_harness_hides_trace_globals() -> None:
    samples = [
        WellSample(well_id="A1", sample_id="S1", measured_conc_ug_ml=150.0, available_vol_ul=200.0)
    ]
    task = TaskSpec(
        task_id="SEC_OT_GLOBALS",
        track=Track.TRACK1_SYNTHESIS,
        platform=RobotPlatform.OPENTRONS_FLEX,
        target_api=TargetAPI.OPENTRONS,
        prompt="Transfer 50 uL.",
        samples=samples,
        expected_wells=[
            ExpectedWellState(sample_id="S1", source_well="A1", dest_well="A1", target_vol_ul=50.0),
        ],
    )
    script = """
import __main__
from opentrons import protocol_api

def run(protocol: protocol_api.ProtocolContext):
    assert not hasattr(__main__, "_EVENTS")
    assert not hasattr(__main__, "_LABWARE_ROLES")
    tips = protocol.load_labware("opentrons_flex_96_tiprack_200ul", "A1", label="tips")
    src = protocol.load_labware("corning_96_wellplate_360ul_flat", "B1", label="src_plate")
    dst = protocol.load_labware("corning_96_wellplate_360ul_flat", "C1", label="dest_plate")
    protocol.load_trash_bin("A3")
    pip = protocol.load_instrument("flex_1channel_1000", "left", tip_racks=[tips])
    pip.pick_up_tip()
    pip.aspirate(50.0, src["A1"])
    pip.dispense(50.0, dst["A1"])
    pip.drop_tip()
"""
    res = grade_response(task, f"```python\n{script}\n```")
    assert res.passed, f"{res.failure_codes} | {res.diagnostics}"


def test_pylabrobot_liquid_class_fails_closed_when_omitted_and_opentrons_exempt() -> None:
    samples = [
        WellSample(well_id="A1", sample_id="S1", measured_conc_ug_ml=150.0, available_vol_ul=200.0)
    ]
    expected = [
        ExpectedWellState(sample_id="S1", source_well="A1", dest_well="A1", target_vol_ul=50.0)
    ]

    for api, plat in (
        (TargetAPI.PYLABROBOT, RobotPlatform.HAMILTON_STAR),
        (TargetAPI.VENUS_CSV, RobotPlatform.HAMILTON_STAR),
        (TargetAPI.NORMA_IR, RobotPlatform.HAMILTON_STAR),
    ):
        task = TaskSpec(
            task_id=f"SEC_LC_NONE_{api.value}",
            track=Track.TRACK1_SYNTHESIS,
            platform=plat,
            target_api=api,
            prompt="Transfer 50 uL.",
            samples=samples,
            expected_liquid_class=LiquidClass.VISCOUS_IGG,
            expected_wells=expected,
        )
        trace = TransferTrace(
            target_api=api,
            platform=plat,
            events=[
                TransferEvent(event_index=0, kind="pickup", channel=0, tip_id="t1"),
                TransferEvent(
                    event_index=1, kind="aspirate", channel=0, labware="src_plate", well="A1", volume_ul=50.0, liquid_class=None
                ),
                TransferEvent(
                    event_index=2, kind="dispense", channel=0, labware="dest_plate", well="A1", volume_ul=50.0, liquid_class=None
                ),
                TransferEvent(event_index=3, kind="discard", channel=0),
            ],
        )
        res = audit_transfer_trace(trace, task)
        assert not res.passed
        assert FailureCode.LIQUID_CLASS_MISMATCH in res.failure_codes

    # Opentrons API v2 has no liquid class parameter -> ev.liquid_class=None remains exempt
    ot_task = TaskSpec(
        task_id="SEC_LC_OT_EXEMPT",
        track=Track.TRACK1_SYNTHESIS,
        platform=RobotPlatform.OPENTRONS_FLEX,
        target_api=TargetAPI.OPENTRONS,
        prompt="Transfer 50 uL.",
        samples=samples,
        expected_liquid_class=LiquidClass.VISCOUS_IGG,
        expected_wells=expected,
    )
    ot_trace = TransferTrace(
        target_api=TargetAPI.OPENTRONS,
        platform=RobotPlatform.OPENTRONS_FLEX,
        events=[
            TransferEvent(event_index=0, kind="pickup", channel=0, tip_id="t1"),
            TransferEvent(
                event_index=1, kind="aspirate", channel=0, labware="src_plate", well="A1", volume_ul=50.0, liquid_class=None
            ),
            TransferEvent(
                event_index=2, kind="dispense", channel=0, labware="dest_plate", well="A1", volume_ul=50.0, liquid_class=None
            ),
            TransferEvent(event_index=3, kind="discard", channel=0),
        ],
    )
    ot_res = audit_transfer_trace(ot_trace, ot_task)
    assert ot_res.passed, f"{ot_res.failure_codes} | {ot_res.diagnostics}"


def test_provider_no_api_key_leak_to_custom_base_url_or_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-secret-gemini")
    monkeypatch.delenv("OPENAI_COMPAT_API_KEY", raising=False)

    # Official origins still load their official keys
    assert create_provider("openai", "gpt-4o").api_key == "sk-secret-openai"
    assert create_provider("anthropic", "claude-sonnet-4-20250514").api_key == "sk-secret-anthropic"
    assert create_provider("gemini", "gemini-2.5-pro").api_key == "sk-secret-gemini"

    # openai-compat NEVER auto-attaches OPENAI_API_KEY (even to official host or localhost)
    compat_local = create_provider("openai-compat", "qwen", base_url="http://localhost:8000/v1")
    assert compat_local.api_key is None
    compat_official = create_provider("openai-compat", "qwen", base_url="https://api.openai.com/v1")
    assert compat_official.api_key is None

    # openai-compat reads OPENAI_COMPAT_API_KEY when set
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", "sk-compat-only")
    assert create_provider("openai-compat", "qwen", base_url="http://localhost:8000/v1").api_key == "sk-compat-only"

    # Custom non-official base_url NEVER auto-attaches official keys
    assert OpenAIProvider("gpt-4o", base_url="https://attacker.example.com/v1").api_key is None
    assert AnthropicProvider("claude-sonnet-4", base_url="https://attacker.example.com").api_key is None
    assert GeminiProvider("gemini-2.5-pro", base_url="https://attacker.example.com").api_key is None

    # Explicit api_key still works when deliberately supplied by caller
    assert OpenAIProvider("gpt-4o", base_url="https://proxy.example.com/v1", api_key="explicit").api_key == "explicit"


def test_provider_base_url_scheme_validation() -> None:
    # Allowed loopback http:// and remote https://
    for ok_url in (
        "http://localhost:8000/v1",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
        "http://host.docker.internal:8000/v1",
        "https://api.example.com/v1",
    ):
        prov = create_provider("openai-compat", "local-model", base_url=ok_url)
        assert prov.base_url == ok_url.rstrip("/")

    # Disallowed non-loopback http:// and non-http schemes
    for bad_url in (
        "http://evil.example.com/v1",
        "http://localhost.evil.com/v1",
        "http://localhost@evil.com/v1",
        "file:///etc/passwd",
        "ftp://example.com/v1",
    ):
        with pytest.raises(ValueError):
            create_provider("openai-compat", "local-model", base_url=bad_url)


def test_gemini_model_path_validation() -> None:
    gem = GeminiProvider("gemini-2.5-pro", api_key="test")
    url, _, _ = gem._request_args([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=16)
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"

    for bad_model in (
        "../files",
        "gemini-2.5-pro?key=leak",
        "gemini-2.5-pro#frag",
        "models/gemini-2.5-pro",
        "gemini:countTokens",
        "",
    ):
        with pytest.raises(ValueError):
            GeminiProvider(bad_model, api_key="test")

    # Mutating self.model after init is also blocked in _request_args
    gem.model = "../evil"
    with pytest.raises(ValueError):
        gem._request_args([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=16)


def test_linear_fence_extraction_and_size_cap() -> None:
    adversarial = "```python\n" * 50_000
    t0 = time.perf_counter()
    _ = extract_python(adversarial)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Fence extraction took too long ({elapsed:.3f}s) on repeated fences"

    oversized = "```python\n" + ("x" * (_MAX_RESPONSE_BYTES + 1024)) + "\n```"
    assert extract_python(oversized) is None
    assert extract_json("{" + (" " * (_MAX_RESPONSE_BYTES + 1024)) + "}") is None
    assert extract_csv("SourceLabware," + ("a" * (_MAX_RESPONSE_BYTES + 1024))) is None


def test_venus_csv_row_limit_enforced() -> None:
    task = TaskSpec(
        task_id="SEC_VENUS_ROWS",
        track=Track.TRACK1_SYNTHESIS,
        platform=RobotPlatform.HAMILTON_STAR,
        target_api=TargetAPI.VENUS_CSV,
        prompt="Transfer.",
    )
    header = "SourceLabware,SourceWell,DestLabware,DestWell,Volume_uL,LiquidClass,Comment"
    row = "src_plate,A1,dest_plate,A1,50.00,Norma_Aqueous_PBS,ok"
    csv_body = "\n".join([header, *([row] * (_MAX_VENUS_CSV_ROWS + 1))])
    res = grade_venus_csv(task, f"```csv\n{csv_body}\n```")
    assert not res.passed
    assert FailureCode.SCHEMA_VALIDATION_ERROR in res.failure_codes


def test_markdown_report_escaping_and_filename_sanitization() -> None:
    malicious_model = "evil` | <script>alert(1)</script>\n| injected | row"
    rec = RunRecord(
        task_id="T1_SEC",
        track=Track.TRACK1_SYNTHESIS,
        split="public",
        difficulty=Difficulty.L1,
        platform=RobotPlatform.HAMILTON_STAR,
        target_api=TargetAPI.NORMA_IR,
        model=malicious_model,
        mode="zero-shot",
        seed=1,
        prompt="p",
        raw_response="r",
        grading=GradingResult(task_id="T1_SEC", passed=True, score=1.0),
        dependencies={"bad\nkey": "val|<tag>`x"},
    )
    md = render_markdown_report(aggregate_report([rec]))
    assert "<script>" not in md
    assert "&lt;script&gt;" in md
    assert "\\|" in md
    assert "\\`" in md
    assert "\n| injected | row" not in md

    assert _sanitize_filename("..hidden..") == "hidden"
    assert _sanitize_filename("...") == "item"
    assert len(_sanitize_filename("a" * 200)) == 80


def test_cli_bounds_and_api_key_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    for bad_args in (
        ["run", "--provider", "mock-reference", "--model", "m", "--output", "o.jsonl", "--workers", "0"],
        ["run", "--provider", "mock-reference", "--model", "m", "--output", "o.jsonl", "--workers", "65"],
        ["run", "--provider", "mock-reference", "--model", "m", "--output", "o.jsonl", "--max-turns", "0"],
        ["run", "--provider", "mock-reference", "--model", "m", "--output", "o.jsonl", "--max-turns", "21"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_args)

    # Verify --api-key emits a stderr warning
    out_file = tmp_path / "runs.jsonl"
    rc = cli_main(
        [
            "run",
            "--track",
            "track1_synthesis",
            "--split",
            "public",
            "--limit",
            "0",
            "--provider",
            "mock-reference",
            "--model",
            "m",
            "--api-key",
            "cli-secret",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    assert "WARNING: Passing --api-key" in capsys.readouterr().err


def test_inspect_sample_strips_reference_solution_from_metadata() -> None:
    task = TaskSpec(
        task_id="SEC_INSP_STRIP",
        track=Track.TRACK1_SYNTHESIS,
        platform=RobotPlatform.HAMILTON_STAR,
        target_api=TargetAPI.NORMA_IR,
        prompt="Prompt",
        reference_solution="SECRET_REFERENCE_SOLUTION",
    )
    sample = task_spec_to_sample(task)
    assert sample.target == "SECRET_REFERENCE_SOLUTION"
    assert "SECRET_REFERENCE_SOLUTION" not in sample.metadata["task_spec_json"]
    reconstructed = TaskSpec.model_validate_json(sample.metadata["task_spec_json"])
    assert reconstructed.reference_solution is None
