"""Exercise the actual built SPA and APIs on an isolated port with the DB unavailable."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright,expect

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"outputs/financial_inclusion/final_verification"
BASE="/api/component02/experiment-05"


def exercise(origin):
    seen,errors,tests=[],[],[]
    def capture(r):
        if r.method=="POST":
            seen.append(r.url)
    with sync_playwright() as pw:
        browser=pw.chromium.launch()
        page=browser.new_page(viewport={"width":1500,"height":980})
        page.set_default_timeout(18000)
        page.on("request",capture)
        page.on("pageerror",lambda err:errors.append(str(err)))
        page.goto(origin+"/dashboard",wait_until="domcontentloaded")
        page.locator("form:has(input[type=password]) button[type=submit]").first.click()
        page.wait_for_url("**/dashboard",wait_until="domcontentloaded")
        page.locator('a[title^="Component 02"]:visible').first.click()
        comparison=page.get_by_text("Research comparison",exact=False).first
        if comparison.is_visible():
            comparison.click()
        page.get_by_role("link",name="Experiment 05").click()
        page.locator("select[name=account_fin]").wait_for()
        dismiss=page.get_by_role("button",name="Dismiss notification")
        while dismiss.is_visible():
            dismiss.click()
        schema=requests.get(origin+BASE+"/form",timeout=5).json()
        assert len(schema["fields"])==17
        initial=page.get_by_text("0 of 3 Completed",exact=False).count()
        assert initial
        def run(label,answers,account,report,expected,mode,snap=False):
            for key in [*schema["fields"],"account_fin","fin11_2"]:
                field=page.locator("select[name="+key+"]")
                value=account if key=="account_fin" else report if key=="fin11_2" else answers.get(key)
                if field.count():
                    field.select_option("" if value is None else str(value))
            if label=="mobile-only":
                page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
                page.screenshot(path=OUT/"web_form.png",full_page=True)
            with page.expect_response("**"+BASE+"/assess") as call:
                page.get_by_role("button",name="Preview both pathways").click()
            assert call.value.status==200
            data=call.value.json()
            p,s=data["profile"],data["assistance"]
            assert p["profile_id"]==expected and s["status"]==mode,(label,p["profile_id"],s["status"])
            assert p["recorded"] is False
            expect(page.get_by_role("region",name="Banking assistance result")).to_contain_text(s["reason"])
            panel=page.get_by_role("region",name="Experiment 05 results")
            text=panel.inner_text()
            assert (p["profile_name"] or "Full profile unavailable") in text
            old=requests.post(origin+"/api/component02/experiment-04/assess",timeout=8,
                json={"scoring_schema_version":"04.1","answers":call.value.request.post_data_json["answers"]}).json()
            assert old["profile_id"]==expected and old["dimensions"]==p["dimensions"] and old["top_gaps"]==p["top_gaps"]
            gauges=panel.locator("svg")
            expect(gauges).to_have_count(5)
            for i,(key,record) in enumerate(p["dimensions"].items()):
                actual=gauges.nth(i).locator("text").text_content()
                if record["points"] is None:
                    assert actual=="—" and record["gap"] is None
                else:
                    assert abs(float(actual)-record["points"])<=.050001
                if key in p["top_gaps"]:
                    assert f"{record['gap']:.1f} points below reference" in text
            for item in p["recommendations"]:
                assert item["action"] in text
            for option in s["options"]:
                assert option in text
            if expected:
                direct=p["direct"]
                assert "Direct K-Means SHAP" in text
                assert f"{direct['margin']:.4f}" in text and f"{direct['base']:.4f}" in text
                for v in direct["contributions"].values():
                    assert f"{v:.4f}" in text
            else:
                assert p["direct"] is None and "Direct K-Means SHAP" not in text
            if mode=="predicted":
                assert "Assistance SHAP" in text and f"{100*s['probability']:.1f}%" in text
            else:
                assert s["probability"] is None and "Assistance SHAP" not in text
            assert page.get_by_text("0 of 3 Completed",exact=False).count()==initial
            if snap:
                page.set_viewport_size({"width":1500,"height":3650})
                panel.evaluate("node=>node.scrollIntoView({block:'center',behavior:'instant'})")
                panel.screenshot(path=OUT/f"web_{label}.png")
                page.set_viewport_size({"width":1500,"height":980})
            tests.append(dict(scenario=label,request=call.value.request.post_data_json,
                              profile=expected,assistance=mode,probability=s["probability"],
                              top=p["top_gaps"],direct=p["direct"],recommendations=len(p["recommendations"])))
            print(label,expected,mode,flush=True)
        high=dict.fromkeys(schema["fields"],1)
        high.update(fin24a=3,fin24b=4)
        low=dict(high,account=0,fin2=2,merchantpay_dig=0,pay_utilities=2,receive_wages=4,
                 receive_transfers=4,domestic_remittances=3,con9=2,internet_use=0,saved=0,fin24a=1,fin24b=1)
        run("complete",high,1,None,"C02-P03","ineligible")
        run("lock",dict(high,con18=2),1,None,"C02-P01","ineligible")
        run("multiple",dict(low,con18=2),0,2,"C02-P00","reported")
        run("estimate",low,0,None,"C02-P02","predicted",True)
        run("uncertain",dict(low,internet_use=1),0,None,"C02-P02","abstained")
        run("mobile-only",dict(low,account=1),0,1,"C02-P02","reported")
        run("phone-free",dict(low,con1=2),0,None,None,"abstained",True)
        run("reported",dict(low,con1=2),0,2,None,"reported")
        run("partial",dict(low,con18=None),0,None,None,"predicted")
        run("sparse",{"con1":1},0,None,None,"abstained")
        assert not errors and not any("/cases/" in r or "/record" in r for r in seen)
        assert requests.post(origin+BASE+"/assess",json={"version":"05.1","answers":{"con1":2,"con9":1}}).status_code==422
        (OUT/"workflow.json").write_text(json.dumps(tests,indent=2))
        browser.close()


if __name__=="__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    root=f"http://127.0.0.1:{port}"
    process=subprocess.Popen([sys.executable,"-m","uvicorn","frontend.api.server:app","--port",str(port),
        "--host","127.0.0.1","--log-level","error"],cwd=ROOT,
        env={**os.environ,"FINSIGHT_DATABASE_URL":"postgresql+psycopg2://127.0.0.1:1/offline"})
    try:
        for _ in range(180):
            try:
                if requests.get(root+"/api/health",timeout=1).ok:break
            except requests.RequestException:
                time.sleep(.25)
        exercise(root)
    finally:
        process.terminate()
        process.wait(timeout=10)
