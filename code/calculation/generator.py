"""固定学号题组与逐项判题；仅依赖 Python 标准库。"""

from __future__ import annotations
import hashlib
import math
import random
import secrets
from fractions import Fraction

VERSION = "2026-fall-hw2-v3"


def identity(mode="student", student_id="", practice_seed=None, version=VERSION):
    if version != VERSION:
        raise ValueError("记录与本次作业不匹配，请选择本作业导出的计算题记录。")
    if mode == "student":
        student_id = str(student_id).strip()
        if (
            not student_id.isascii()
            or not student_id.isdigit()
            or not 4 <= len(student_id) <= 20
        ):
            raise ValueError("请输入 4–20 位数字学号。")
        return {"mode": mode, "student_id": student_id, "version": VERSION}
    if mode == "practice":
        seed = secrets.randbelow(2**32) if practice_seed is None else int(practice_seed)
        if not 0 <= seed < 2**32:
            raise ValueError("练习题种子超出范围。")
        return {"mode": mode, "practice_seed": seed, "version": VERSION}
    raise ValueError("未知题组模式。")


class Builder:
    def __init__(self, rng):
        self.rng, self.sections, self.answers = rng, [], {}

    def section(self, key, title, points, source, text, table=None, visual=None):
        part = dict(
            id=key,
            title=title,
            points=points,
            source=source,
            text=text,
            table=table,
            visual=visual,
            fields=[],
        )
        self.sections.append(part)
        return part

    def field(self, section, suffix, label, expected, points, hint, options=None):
        key = section["id"] + "." + suffix
        field = dict(
            id=key,
            label=label,
            points=points,
            hint=hint,
            kind="choice" if options else "number",
        )
        if options:
            options = [{"value": k, "label": v} for k, v in options]
            self.rng.shuffle(options)
            field["options"] = options
        section["fields"].append(field)
        self.answers[key] = expected


def generate_question(request):
    ident = identity(**request)
    token = ident.get("student_id", str(ident.get("practice_seed")))
    digest = hashlib.sha256((VERSION + ident["mode"] + token).encode()).hexdigest()
    # 两道大题独立随机流，修改一道题的内部采样不会改变另一道题。
    from supervised import build_supervised
    from reinforcement import build_reinforcement

    parts, expected = [], {}
    for topic, build in [("sl", build_supervised), ("rl", build_reinforcement)]:
        rng = random.Random(
            int(hashlib.sha256((digest + topic).encode()).hexdigest(), 16)
        )
        b = Builder(rng)
        build(b)
        from presentation import statement_html, label_html
        for section in b.sections:
            section["statement_html"] = statement_html(section)
            for field in section["fields"]:
                field["label_html"] = label_html(field)
        parts.extend(b.sections)
        expected.update(b.answers)
    public = dict(
        identity=ident,
        question_id=digest[:16],
        sections=parts,
        source_label=(
            "学号 " + token if ident["mode"] == "student" else "随机练习 " + token
        ),
        tolerance="数值可填整数、小数或分数；近似结果四舍五入保留至少 3 位小数，整数和精确有限小数无需补零。绝对容差 0.0005，相对容差 0.0001（边界含极小浮点误差余量）。",
    )
    return public, expected


def parse_number(value):
    if isinstance(value, bool):
        raise ValueError("请填写数值。")
    text = str(value).strip()
    if len(text) > 80:
        raise ValueError("数值过长。")
    try:
        x = float(Fraction(text)) if "/" in text else float(text)
    except (ValueError, ZeroDivisionError, OverflowError):
        raise ValueError("请填写有限小数或分数（例如 1/3）。") from None
    if not math.isfinite(x):
        raise ValueError("不接受 NaN 或无穷大。")
    return x


def check_answer(request, answers, section_id=None):
    question, expected = generate_question(request)
    if not isinstance(answers, dict):
        raise ValueError("答案记录格式不正确。")
    results, sections = {}, {}
    valid_sections = {s["id"] for s in question["sections"]}
    if section_id is not None and section_id not in valid_sections:
        raise ValueError("小题编号不正确。")
    for section in question["sections"]:
        if section_id and section["id"] != section_id:
            continue
        for field in section["fields"]:
            key, value = field["id"], answers.get(field["id"], "")
            result = {"state": "empty", "message": "尚未填写", "earned": 0}
            if value is not None and str(value).strip() != "":
                try:
                    good = (
                        (str(value) == expected[key])
                        if field["kind"] == "choice"
                        else math.isclose(
                            parse_number(value),
                            expected[key],
                            # Allow floating-point noise at the three-decimal rounding boundary.
                            abs_tol=0.0005 + 1e-12,
                            rel_tol=0.0001,
                        )
                    )
                    result = dict(
                        state="correct" if good else "wrong",
                        message="正确" if good else "答案未通过。自查提示：" + field["hint"],
                        earned=field["points"] if good else 0,
                    )
                except ValueError as exc:
                    result = dict(state="invalid", message=str(exc), earned=0)
            results[key] = result
        keys = [f["id"] for f in section["fields"]]
        sections[section["id"]] = dict(
            passed=all(results[k]["state"] == "correct" for k in keys),
            earned=round(sum(results[k]["earned"] for k in keys), 4),
            total=section["points"],
        )
    topics = {}
    for topic in ["sl", "rl"]:
        ids = [s["id"] for s in question["sections"] if s["id"].startswith(topic)]
        checked = all(k in sections for k in ids)
        topics[topic] = dict(
            passed=checked and all(sections[k]["passed"] for k in ids),
            earned=round(sum(sections[k]["earned"] for k in ids if k in sections), 4),
            complete_check=checked,
            total=25,
        )
    return dict(
        identity=question["identity"],
        question_id=question["question_id"],
        fields=results,
        sections=sections,
        topics=topics,
        all_correct=all(t["passed"] for t in topics.values()),
    )
