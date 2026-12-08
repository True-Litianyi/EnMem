"""Unit tests for EnMem-VPE black-box OPC advisor, serializer, layouts, and dry-run helpers."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from enmem.litho_vpe.model import compute_candidate_utility
from enmem.litho_vpe.rdb_clipper import parse_calibre_rdb
from enmem.litho_vpe.serializer import (
    compute_composite_reward,
    extract_knobs_from_svrf,
    serialize_candidate,
    unified_svrf_diff,
    update_knobs_from_diff,
    update_knobs_from_ops,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARENA_DIR = REPO_ROOT / "examples" / "litho_arena"


class TestEnMemLithoVPE(unittest.TestCase):
    def test_svrf_serializer_strips_case_ids(self) -> None:
        parent = "max_opc_move 0.05\nmax_iter_movement 0.005\nOPC_ITERATION 5\n"
        child = "max_opc_move 0.08\nmax_iter_movement 0.005\nOPC_ITERATION 5\n"
        knobs = extract_knobs_from_svrf(parent)
        self.assertEqual(knobs["max_opc_move"], "0.05")
        txt = serialize_candidate(
            domain="metal",
            pattern_family="very_dense",
            before_metrics={"edge_normal_max_epe_nm": 27.49, "edge_normal_mean_epe_nm": 3.2},
            parent_deck=parent,
            child_deck=child,
            hotspots_summary="hs1:+27.5nm",
        )
        self.assertIn("[DOMAIN] metal | [FAMILY] very_dense", txt)
        self.assertIn("max_opc_move 0.08", txt)
        self.assertNotIn("metal_09", txt)

    def test_knob_update_and_reward_helpers(self) -> None:
        parent = "max_opc_move 0.05\nminwidth 0.030\n"
        child = "max_opc_move 0.08\nminwidth 0.030\n"
        base = extract_knobs_from_svrf(parent)
        diff = unified_svrf_diff(parent, child)
        after_diff = update_knobs_from_diff(base, diff)
        after_ops = update_knobs_from_ops(base, [{"command": "max_opc_move", "value": "0.08"}])
        self.assertEqual(after_diff["max_opc_move"], "0.08")
        self.assertEqual(after_ops["max_opc_move"], "0.08")

        rew_ok, dmax_ok, qfail_ok = compute_composite_reward(
            {"edge_normal_max_epe_nm": 25.0, "pv_band_area_per_target_edge_um": 0.020},
            {"edge_normal_max_epe_nm": 21.5, "pv_band_area_per_target_edge_um": 0.019},
            feasible=True,
            measurement_valid=True,
        )
        rew_bad, _, qfail_bad = compute_composite_reward(
            {"edge_normal_max_epe_nm": 25.0},
            {"edge_normal_max_epe_nm": 24.0},
            feasible=False,
            measurement_valid=True,
        )
        self.assertEqual(qfail_ok, 0)
        self.assertEqual(qfail_bad, 1)
        self.assertAlmostEqual(dmax_ok, 3.5, places=3)
        self.assertGreater(rew_ok, rew_bad)

    def test_ev_vs_linear_utility_ordering(self) -> None:
        ev_bold = compute_candidate_utility(p_fail=0.20, p_imp=0.80, pred_delta_nm=4.0, rank_score=3.0, rule="ev")
        ev_timid = compute_candidate_utility(p_fail=0.02, p_imp=0.05, pred_delta_nm=0.0, rank_score=2.0, rule="ev")
        lin_bold = compute_candidate_utility(p_fail=0.20, p_imp=0.80, pred_delta_nm=4.0, rank_score=3.0, rule="linear")
        lin_timid = compute_candidate_utility(p_fail=0.02, p_imp=0.05, pred_delta_nm=0.0, rank_score=2.0, rule="linear")
        self.assertGreater(ev_bold, ev_timid)
        self.assertGreater(ev_bold - ev_timid, lin_bold - lin_timid)

    def test_parse_calibre_rdb(self) -> None:
        rdb_sample = (
            "test_case 10000\n"
            "EPE_VIOLATION\n"
            "0 0 0 comment\n"
            "p 1 1\n"
            "max_magnitude 0.0215\n"
            "10000 20000 30000 40000\n"
            "p 2 1\n"
            "max_magnitude 0.0080\n"
            "50000 50000 60000 60000\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.rdb"
            p.write_text(rdb_sample, encoding="utf-8")
            items = parse_calibre_rdb(p)
        self.assertEqual(len(items), 2)
        self.assertAlmostEqual(items[0]["max_magnitude_nm"], 21.5, places=3)
        self.assertEqual(items[0]["bbox_um"], [1.0, 2.0, 3.0, 4.0])

    def test_freepdk45_layouts_and_sanitization(self) -> None:
        layouts_dir = ARENA_DIR / "layouts_freepdk45"
        cases_doc = json.loads((layouts_dir / "cases.json").read_text(encoding="utf-8"))
        cases = cases_doc.get("cases", [])
        self.assertEqual(len(cases), 20)
        for c in cases:
            cid = c["case_id"]
            cdir = layouts_dir / "cases" / cid
            self.assertTrue((cdir / "layout.gds").is_file(), f"Missing layout.gds for {cid}")
            svrf = (cdir / "R0.svrf").read_text(encoding="utf-8")
            self.assertIn("@LITHO_MODEL_ROOT@", svrf, f"Missing model placeholder in {cid}")
            for forbidden in ("10.15.", "/home/", "/data/", "license.dat"):
                self.assertNotIn(forbidden, svrf, f"Sanitization leak {forbidden} in {cid}")

    def test_dry_run_candidates_on_unseen_metal09(self) -> None:
        if str(ARENA_DIR) not in sys.path:
            sys.path.insert(0, str(ARENA_DIR))
        import play_calibre_closed_loop as player  # noqa: E402

        r0_path = ARENA_DIR / "layouts_freepdk45" / "cases" / "metal_09" / "R0.svrf"
        r0_deck = r0_path.read_text(encoding="utf-8")
        cands = player._dry_run_candidates(r0_deck)
        self.assertEqual(len(cands), 4)
        serialized = {
            serialize_candidate(
                domain="metal",
                pattern_family="very_dense",
                before_metrics={"edge_normal_max_epe_nm": 27.49, "edge_normal_mean_epe_nm": 3.0},
                parent_deck=r0_deck,
                child_deck=deck,
            )
            for _, deck in cands
        }
        self.assertEqual(len(serialized), 4)

    def test_safetensors_metadata_headers_when_present(self) -> None:
        ckpt_dir = REPO_ROOT / "checkpoints"
        manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "enmem.vpe.checkpoints/1")
        from safetensors import safe_open  # noqa: E402

        for entry in manifest["checkpoints"]:
            p = ckpt_dir / entry["filename"]
            if p.exists():
                with safe_open(str(p), framework="pt", device="cpu") as f:
                    meta = f.metadata() or {}
                self.assertEqual(meta.get("tag"), entry["tag"])
                self.assertEqual(meta.get("model_name"), entry["model_name"])
                self.assertEqual(int(meta.get("max_len", 0)), int(entry["max_len"]))


    def test_showdown_40r_results_and_milestones(self) -> None:
        results_dir = ARENA_DIR / "results"
        report = json.loads((results_dir / "showdown_40r_report.json").read_text(encoding="utf-8"))
        curves = json.loads((results_dir / "showdown_40r_curves.json").read_text(encoding="utf-8"))
        for arm in ("baseline", "dlec_v4_ev", "gbdt_ev"):
            self.assertIn(arm, report)
            self.assertEqual(len(curves["arms"][arm]["mean_best_epe_t0_to_t40"]), 41)
        self.assertAlmostEqual(report["dlec_v4_ev"]["milestones"]["20"]["mean_best_epe_nm"], 14.744, places=3)
        self.assertAlmostEqual(report["dlec_v4_ev"]["mean_final_epe_nm"], 13.825, places=3)

        if str(ARENA_DIR) not in sys.path:
            sys.path.insert(0, str(ARENA_DIR))
        from run_long_showdown import compute_milestones  # noqa: E402
        from gbdt_scorer_service import _edit_text  # noqa: E402

        fake_traj = [
            {"trial": t, "feasible": (t % 10 != 0), "best_epe_nm": 20.0 - 0.15 * t}
            for t in range(1, 41)
        ]
        ms = compute_milestones(22.0, fake_traj)
        self.assertEqual(sorted(ms.keys()), ["12", "20", "30", "40"])
        self.assertEqual(_edit_text([{"text": "abc [EDIT_CMDS] cmd1"}]), ["[EDIT_CMDS] cmd1"])


if __name__ == "__main__":
    unittest.main()
