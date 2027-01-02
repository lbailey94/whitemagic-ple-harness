from __future__ import annotations

import serve
from harness import context_waterfall
from harness.domain_verifiers import discipline_mep_spatial, discipline_structural


def test_c094_low_quota_defaults() -> None:
    assert serve.DEFAULT_MAX_API_RETRIES == 2
    assert serve.DEFAULT_MAX_CONSECUTIVE_IMAGE_TURNS == 1
    assert context_waterfall.DEFAULT_MAX_ACTIVE_IMAGES == 1


def test_c094_rate_limit_waits_honor_max_api_retries() -> None:
    agent = serve.Agent.__new__(serve.Agent)
    agent.max_api_retries = 2
    waits = agent._rate_limit_retry_waits()
    assert len(waits) == 2

    agent.max_api_retries = 0
    assert agent._rate_limit_retry_waits() == []

    agent.max_api_retries = 20
    assert len(agent._rate_limit_retry_waits()) == len(serve.RATE_LIMIT_RETRY_DELAYS)


def test_c094_derived_embed_spacing_catches_violation() -> None:
    tables = [
        (
            "lateral.xlsx[Piers]",
            [
                {"pier_id": "S01-P1", "width_ft": 12.0, "embeds": 2},
                {"pier_id": "S02-P1", "width_ft": 12.0, "embeds": 4},
            ],
        )
    ]
    spec = "max embed spacing <= 48 in"
    errs, dirs = discipline_structural._check_embed_spacing_derived(tables, spec)
    assert len(errs) == 1
    assert "S01-P1" in errs[0]
    assert "72.00 in > 48 in" in errs[0]
    assert dirs

    errs_ok, _ = discipline_structural._check_embed_spacing_derived(
        [("lateral.xlsx[Piers]", [{"pier_id": "S02-P1", "width_ft": 12.0, "embeds": 4}])],
        spec,
    )
    assert errs_ok == []


def test_c094_cross_sheet_convergence_agreement() -> None:
    bad_tables = [
        ("lat.xlsx[Diaphragm]", [{"scenario": "W01", "unit_shear_plf": 674.5}]),
        ("lat.xlsx[ShearWalls]", [{"scenario": "W01", "reaction_kips": 40.0}]),
        (
            "lat.xlsx[Convergence]",
            [
                {"level": 1, "mesh_size_ft": 8, "max_unit_shear_plf": 610.0, "key_reaction_kips": 35.0},
                {"level": 2, "mesh_size_ft": 4, "max_unit_shear_plf": 520.0, "key_reaction_kips": 60.0},
            ],
        ),
    ]
    errs, dirs = discipline_structural._check_cross_sheet_convergence_agreement(bad_tables)
    assert len(errs) == 2
    assert any("unit_shear" in e for e in errs)
    assert any("reaction" in e for e in errs)
    assert len(dirs) == 2

    ok_tables = [
        ("lat.xlsx[Diaphragm]", [{"scenario": "W01", "unit_shear_plf": 674.5}]),
        ("lat.xlsx[ShearWalls]", [{"scenario": "W01", "reaction_kips": 40.0}]),
        (
            "lat.xlsx[Convergence]",
            [{"level": 2, "mesh_size_ft": 4, "max_unit_shear_plf": 670.0, "key_reaction_kips": 39.5}],
        ),
    ]
    errs_ok, _ = discipline_structural._check_cross_sheet_convergence_agreement(ok_tables)
    assert errs_ok == []


def test_c094_mep_generator_without_ifc_emits_directive(tmp_path) -> None:
    sol = tmp_path / "solution.py"
    sol.write_text("import ifcopenshell\ndef main(): pass\n", encoding="utf-8")
    res = discipline_mep_spatial.verify_deliverables(tmp_path, final_message="done", instruction="")
    clash = next(c for c in res["checks"] if c["name"] == "ifc_spatial_clash")
    assert "UNVERIFIED" in clash["detail"]
    assert any("export a temporary .ifc" in d for d in res["repair_directives"])
