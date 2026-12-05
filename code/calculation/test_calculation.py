"""计算题的公开回归检查：python -m pytest code/calculation/test_calculation.py。"""

import copy
import math
from decimal import Decimal, ROUND_HALF_UP
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import generate_question, check_answer, parse_number


def test_stable_and_versioned_question():
    req = {"mode": "student", "student_id": "2026012345"}
    assert generate_question(req) == generate_question(req)
    assert (
        generate_question(req)[0]["question_id"]
        != generate_question({"mode": "practice", "practice_seed": 2026012345})[0][
            "question_id"
        ]
    )


def test_points_and_perfect_answers_over_many_ids():
    for i in range(60):
        req = {"mode": "student", "student_id": str(2026000000 + i)}
        q, a = generate_question(req)
        for prefix in ["sl", "rl"]:
            sections = [s for s in q["sections"] if s["id"].startswith(prefix)]
            assert sum(s["points"] for s in sections) == 25
            for s in sections:
                assert math.isclose(sum(f["points"] for f in s["fields"]), s["points"])
        assert len(a) == 45
        result = check_answer(req, a)
        assert result["all_correct"]
        assert all(t["earned"] == 25 for t in result["topics"].values())
        rounded = {k: str(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
                   if isinstance(v, (float, int)) else v for k, v in a.items()}
        assert check_answer(req, rounded)["all_correct"]


def test_wrong_then_correct_and_field_feedback():
    req = {"mode": "student", "student_id": "2026012345"}
    _, a = generate_question(req)
    a["rlC.target"] += 1
    result = check_answer(req, a)
    assert not result["all_correct"] and result["topics"]["sl"]["passed"]
    assert result["fields"]["rlC.target"]["state"] == "wrong"
    assert result["fields"]["rlC.new"]["state"] == "correct"
    a["rlC.target"] -= 1
    for _ in range(3):
        assert check_answer(req, a)["all_correct"]


def test_missing_invalid_and_partial():
    req = {"mode": "student", "student_id": "2026012345"}
    _, a = generate_question(req)
    a["slB.loss"] = "nan"
    a.pop("slB.gb")
    result = check_answer(req, a, "slB")
    assert result["fields"]["slB.loss"]["state"] == "invalid"
    assert result["fields"]["slB.gb"]["state"] == "empty"
    assert not result["topics"]["sl"]["passed"]
    assert set(result["sections"]) == {"slB"}
    assert math.isclose(parse_number("1/3"), 1 / 3)
    assert "expected" not in str(result)


def test_rl_targets_independent_relationships():
    req = {"mode": "student", "student_id": "2026012345"}
    q, a = generate_question(req)
    v = q["sections"][4]["visual"]
    r1, r2 = v["rewards"]
    g = v["gamma"]
    assert a["rlA.G0"] == r1 + g * r2
    assert a["rlB.mc_new"] == (3*q["sections"][5]["display_data"]["va"]+a["rlA.G0"])/4
    assert a["rlC.target"] == r1 + g * 4
    assert a["rlC.terminal"] == r2
    assert a["rlD.theta"] == 0.2 * g * r2 * 0.5
    # 不把轨迹的实际下一动作 Q=1 当作 Q-learning 的目标。
    assert a["rlC.target"] != r1 + g * 1


def test_concept_keys_and_wrong_options():
    # 概念题与数值题分别检查。
    concepts = {"slA.cv_cost": "K", "slA.loocv": "cost", "slB.l1_geometry": "corners",
                "slB.regularizer": "l1", "rlB.mc_bias": "unbiased", "rlB.td_tradeoff": "bootstrap",
                "rlD.replay": "correlation", "rlD.target_network": "stable"}
    for sid in ["00001234", "2026110301", "2026110302"]:
        req = {"mode": "student", "student_id": sid}
        q, _ = generate_question(req)
        fields = {f["id"]: f for s in q["sections"] for f in s["fields"]}
        for key, answer in concepts.items():
            assert check_answer(req, {key: answer})["fields"][key]["state"] == "correct"
            for option in fields[key]["options"]:
                if option["value"] != answer:
                    assert check_answer(req, {key: option["value"]})["fields"][key]["earned"] == 0


def test_three_decimal_boundary_and_clear_errors(monkeypatch):
    import generator
    original = generator.generate_question
    def question_with_boundary(request):
        q, answers = original(request)
        answers["slB.loss"] = 1.2345
        return q, answers
    monkeypatch.setattr(generator, "generate_question", question_with_boundary)
    request = {"mode": "student", "student_id": "2026110501"}
    for value in ["1.235", "1.2345", "2469/2000"]:
        assert check_answer(request, {"slB.loss": value})["fields"]["slB.loss"]["state"] == "correct"
    for value in ["1.236", "1.23", "ln(2)"]:
        # A clearly incorrect rounded value and invalid expression must not pass.
        assert check_answer(request, {"slB.loss": value})["fields"]["slB.loss"]["state"] != "correct"
