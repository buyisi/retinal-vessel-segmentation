"""Standalone in-memory report. Images and files never pass through the model client."""

import base64
from html import escape
from course import LESSONS, GUIDE, display, findings, log_text, parameters, interpret
from version_library import versions, metrics_at, scope_name
from image_evidence import case, image_summary, HINT
from lesson_agent import comparison_lines, reason_topics, HYP


def make_report(pairs, region, answer=None, images=False):
    def e(x):
        return escape(str(x))

    def table(rows):
        return (
            "<table>"
            + "".join(
                "<tr>" + "".join("<td>" + e(x) + "</td>" for x in items) + "</tr>" for items in rows
            )
            + "</table>"
        )

    html = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'"><title>眼底血管实验报告</title>
<style>body{max-width:920px;margin:auto;padding:28px;font:15px/1.7 sans-serif;color:#14343c}h2,h1{color:#07675b}table{border-collapse:collapse;width:100%}td{padding:6px;border-bottom:1px solid #cde1db}td:first-child{width:24%}figure{display:inline-block;width:22%;margin:1%}img{width:100%}p{overflow-wrap:anywhere}@media print{tr,figure{break-inside:avoid}}</style><body><h1>眼底血管实验学习报告</h1><p>仅供算法学习。主实验统一阈值 0.35，以下为所选归档结果。单图观察和总体评分分开记录。</p>"""
    ]
    if len(pairs) > 1:
        html += ["<h2>对照观察</h2>"] + ["<p>" + e(x) + "</p>" for x in comparison_lines(pairs, region)]
        html += ["<p>可能原因　" + e(HYP[x]) + "</p>" for x in reason_topics(pairs)]
        html.append("<p>仍需验证　不能根据单次差异断言因果关系。</p>")
    for uid, t in pairs:
        r = versions()[uid]
        title, goal, tip = LESSONS[r["experiment"]]
        stats = metrics_at(r, t)
        item = case(uid, t, region)
        html.extend(
            [
                f"<h2>{e(uid)} · {e(title)} · {e(t)}</h2>",
                f"<p>{e(goal)}</p>",
                table(parameters(r, t).items()),
                "<p>" + e(log_text(r)) + "</p>",
                "<h3>" + e(scope_name(r)) + " · 总体指标</h3>",
                table(
                    (v[0], display(k, stats.get(k)), interpret(k, stats.get(k)))
                    for k, v in GUIDE.items()
                ),
                "<p>" + e(findings(r, t)) + "</p>",
                "<p>主实验结论（0.35）　" + e(r["conclusion"]) + "</p>",
                "<p>学习提示　" + e(tip) + "</p>",
                "<h3>代表图 · " + e(r["example"]) + " · " + e(region) + "</h3>",
                "<p>" + e(item["status"]) + " " + e(image_summary(item["stats"])) + "</p>",
            ]
        )
        if images:
            pics = item["pictures"].copy()
            if uid == "B13-single":
                for s in r["seed"]:
                    pics["种子 " + s] = case("B12-B11-" + s, t, region)["pictures"].get("预测")
            for name, pic in pics.items():
                if pic:
                    html.append(
                        '<figure><img alt="'
                        + e(name)
                        + '" src="data:image/png;base64,'
                        + base64.b64encode(pic).decode()
                        + '"><figcaption>'
                        + e(name)
                        + "</figcaption></figure>"
                    )
        html.append("<p>来源　" + e(" · ".join(r["sources"])) + "</p>")
    if answer:
        html.append("<h2>学习助手 · " + e(answer["route"]) + "</h2>")
        if answer.get("focus"):
            html.append("<p>模型选读　" + e(answer["focus"]) + "</p>")
        for tag, k in (("实验事实", "facts"), ("可能原因", "hypotheses"), ("仍需验证", "limits")):
            html.append("<h3>" + tag + "</h3>")
            html += ["<p>" + e(x) + "</p>" for x in answer[k]]
        html.append("<p>" + e(answer.get("concept", "")) + "</p>")
        html += ["<p>" + e(item["source"]) + "</p>" for item in answer["sources"]]
    html.append("<p>" + e(HINT) + "</p></body></html>")
    return "".join(html).encode("utf-8")
