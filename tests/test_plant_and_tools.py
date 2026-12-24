"""Database, simulator, ML model and the agent's tools."""
import sqlite3

import pytest

import foreman.db as db
import foreman.model as model
import foreman.simulate as simulate
import foreman.tools as tools
import foreman.workorders as W
from conftest import ROOT as ROOT_DIR


# ---------- database ----------

def test_connection_closes_after_with(plant):
    with db.get_conn() as conn:
        conn.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")          # closed: no leaked connections in long-running processes


def test_connection_commits(plant, sql):
    with db.get_conn() as conn:
        conn.execute("UPDATE spare_parts SET qty_in_stock = 99 WHERE part_no = 'CF-90'")
    assert sql("SELECT qty_in_stock FROM spare_parts WHERE part_no = 'CF-90'")[0]["qty_in_stock"] == 99


# ---------- simulator ----------

def test_plant_has_12_machines_3_models_and_parts(plant, sql):
    machines = sql("SELECT * FROM machines")
    assert len(machines) == 12
    assert {m["model"] for m in machines} == {"VM-200", "VM-350", "HM-500"}
    assert {p["part_no"] for p in sql("SELECT part_no FROM spare_parts")} == {
        "SB-7205", "SB-7310", "TH-12", "CF-90", "FN-40", "MB-3K"}


def test_clean_plant_has_no_alerts(plant):
    assert not [m for m in tools.list_at_risk_machines(100) if m["alert"]]


@pytest.mark.parametrize("kind, expected", [
    ("power", "power failure"), ("overstrain", "overstrain failure"),
    ("heat", "heat dissipation failure"), ("tool_wear", "tool wear failure")])
@pytest.mark.parametrize("machine", ["M-02", "M-07", "M-10"])
def test_each_fault_kind_is_detected_on_each_model(plant, machine, kind, expected):
    simulate.inject_fault(machine, kind)
    r = tools.predict_failure_risk(machine)
    assert r["alert"] is True
    assert r["likely_failure_type"] == expected


def test_power_fault_matches_the_original_demo_values(plant):
    simulate.inject_fault("M-07")                  # default stays "power", as before
    r = tools.predict_failure_risk("M-07")
    assert r["likely_failure_type"] == "power failure" and r["risk"] >= 0.99


def test_inject_fault_rejects_unknown_machine_and_kind(plant):
    with pytest.raises(ValueError):
        simulate.inject_fault("M-99")
    with pytest.raises(ValueError):
        simulate.inject_fault("M-07", "explosion")


def test_injecting_twice_still_works(plant):
    simulate.inject_fault("M-05")
    simulate.inject_fault("M-05", "heat")
    assert tools.predict_failure_risk("M-05")["likely_failure_type"] == "heat dissipation failure"


def test_rebuild_keeps_work_orders_but_reset_clears_everything(plant, sql, fake_llm):
    import foreman.workflow as workflow
    fake_llm()
    simulate.inject_fault("M-07")
    workflow.start_alert("M-07")
    assert len(W.list_work_orders()) == 1
    with db.get_conn() as conn:
        conn.execute("UPDATE spare_parts SET qty_in_stock = 0 WHERE part_no = 'CF-90'")

    simulate.main()                                 # plain rebuild: work orders stay
    assert len(W.list_work_orders()) == 1

    simulate.reset_factory()                        # clean slate
    assert W.list_work_orders() == []
    assert workflow.list_runs() == []
    assert sql("SELECT qty_in_stock FROM spare_parts WHERE part_no = 'CF-90'")[0]["qty_in_stock"] == 6
    assert not [m for m in tools.list_at_risk_machines(100) if m["alert"]]


def test_simulate_no_longer_creates_old_work_order_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "fresh.db")
    simulate.main()
    with db.get_conn() as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "work_orders" not in tables              # workorders.py creates it, with the right columns
    assert W.list_work_orders() == []               # and it does so on first use


# ---------- ML model ----------

def test_risk_result_types_are_plain_python(plant):
    simulate.inject_fault("M-07")
    r = model.predict_failure_risk("M-07")
    assert type(r["alert"]) is bool and type(r["risk"]) is float and type(r["reading_time"]) is str


def test_unknown_machine_is_an_error_not_a_crash(plant):
    assert "error" in tools.predict_failure_risk("M-99")
    assert "error" in tools.get_machine_info("M-99")
    assert "error" in tools.get_sensor_history("M-99")


def test_missing_model_file_gives_clear_message(plant, tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MODELS", tmp_path / "nowhere")
    monkeypatch.setattr(model, "_bundle", None)
    with pytest.raises(FileNotFoundError, match="python -m foreman.model"):
        model.predict_failure_risk("M-01")


# ---------- tools ----------

def test_risk_includes_sop_model_and_parts_with_fit(plant):
    simulate.inject_fault("M-10")                   # HM-500
    r = tools.predict_failure_risk("M-10")
    assert r["sop"] == "SOP-03" and r["model"] == "HM-500"
    assert r["sop_parts"] == [{"part_no": "MB-3K", "name": "Spindle motor brushes",
                               "qty_in_stock": 2, "fits_this_machine": True}]


def test_sop_parts_marks_parts_that_dont_fit(plant):
    simulate.inject_fault("M-07")                   # VM-350: MB-3K is HM-500 only
    assert tools.predict_failure_risk("M-07")["sop_parts"][0]["fits_this_machine"] is False


def test_overstrain_parts_on_vm350(plant):
    simulate.inject_fault("M-06", "overstrain")
    parts = {p["part_no"]: p["fits_this_machine"] for p in tools.predict_failure_risk("M-06")["sop_parts"]}
    assert parts == {"SB-7205": True, "SB-7310": False, "TH-12": True}


def test_no_sop_parts_without_alert(plant):
    r = tools.predict_failure_risk("M-01")
    assert r["alert"] is False and "sop_parts" not in r and r["sop"] is None


@pytest.mark.parametrize("sop_id", ["SOP-03", "sop-03", "SOP 3", "SOP03", "3", " SOP-3 ", "sop_03"])
def test_get_sop_accepts_common_forms(sop_id):
    assert tools.get_sop(sop_id)["sop_id"] == "SOP-03"


@pytest.mark.parametrize("bad", ["SOP-99", "abc", "", "SOP-", "../../etc/passwd", "SOP-3; DROP TABLE"])
def test_get_sop_bad_ids_are_errors(bad):
    assert "error" in tools.get_sop(bad)


def test_get_sop_parts_exclude_machine_models():
    assert tools.get_sop("SOP-01")["part_numbers"] == ["TH-12"]       # VM-200 etc. are not parts
    assert tools.get_sop("SOP-05")["part_numbers"] == []
    assert "Never bypass door interlocks" in tools.get_sop("SOP-05")["text"]


def test_check_parts_machine_is_optional(plant):
    rows = tools.check_spare_parts("coolant filter")
    assert rows[0]["part_no"] == "CF-90" and "fits_this_machine" not in rows[0]


def test_check_parts_fit_for_machine(plant):
    fit = {r["part_no"]: r["fits_this_machine"] for r in tools.check_spare_parts("spindle bearing", "M-03")}
    assert fit == {"SB-7205": True, "SB-7310": False}


def test_check_parts_unknown_part_and_odd_input(plant):
    assert "result" in tools.check_spare_parts("impeller")
    assert "result" in tools.check_spare_parts("%' OR 1=1 --")           # no SQL injection
    assert isinstance(tools.check_spare_parts("SB-7205", "M-99"), list)  # unknown machine: no crash


def test_sensor_history_is_capped(plant):
    assert tools.get_sensor_history("M-01", 10_000)["n_readings"] == 200


def test_at_risk_list_is_sorted(plant):
    simulate.inject_fault("M-04")
    ranked = tools.list_at_risk_machines(100)
    assert len(ranked) == 12 and ranked[0]["machine_id"] == "M-04"
    assert [r["risk"] for r in ranked] == sorted((r["risk"] for r in ranked), reverse=True)


def test_search_manuals_doc_type_is_passed_through(plant, monkeypatch):
    seen = {}

    def spy(query, equipment_type=None, doc_types=None, **kw):
        seen["doc_types"] = doc_types
        return []
    monkeypatch.setattr(tools, "search", spy)
    for doc_type, expected in [("sop", ["sop"]), ("any", None), ("", None), (None, None)]:
        tools.search_manuals("x", doc_type)
        assert seen["doc_types"] == expected


def test_every_tool_schema_has_a_function():
    names = {s["function"]["name"] for s in tools.TOOL_SCHEMAS}
    assert names == set(tools.FUNCTIONS)
    assert "get_sop" in names and "draft_work_order" in names
    assert not any("approve" in n or "reject" in n for n in names)        # human-only actions


def test_starts_without_a_env_file(tmp_path):
    """A fresh clone has no .env: importing everything must still work (defaults = local Ollama)."""
    import os, subprocess, sys
    root = tmp_path / "clone"
    import shutil
    shutil.copytree(ROOT_DIR, root, ignore=shutil.ignore_patterns(".env", ".venv", "data", "models", ".git", "__pycache__"))
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "LLM_MODEL", "LLM_BASE_URL")}
    env["PYTHONPATH"] = os.pathsep.join([str(root), *sys.path])
    code = ("import sys, types\n"
            "for n in ('sentence_transformers', 'chromadb', 'pymupdf4llm'):\n"
            "    try: __import__(n)\n"
            "    except Exception: sys.modules[n] = types.SimpleNamespace(SentenceTransformer=None, CrossEncoder=None,"
            " PersistentClient=None, to_markdown=None)\n"
            "import foreman.agent, foreman.workflow, foreman.config as c\n"
            "print(c.LLM_MODEL, c.LLM_BASE_URL)")
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-500:]
    assert "localhost:11434" in out.stdout
