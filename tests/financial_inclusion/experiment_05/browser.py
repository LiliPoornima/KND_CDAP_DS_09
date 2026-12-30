"""Live browser smoke test against the built FinSight app, with an offline DB."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import requests
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"outputs/financial_inclusion/experiment_05"


def browser(origin):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width":1500,"height":980})
        page.set_default_timeout(15000)
        requests_seen, errors = [], []
        page.on("request",lambda r:requests_seen.append(r.url) if r.method=="POST" else None)
        page.on("pageerror",lambda err:errors.append(str(err)))
        page.goto(origin+"/dashboard",wait_until="domcontentloaded")
        page.locator("form:has(input[type=password]) button[type=submit]").first.click()
        page.wait_for_url("**/dashboard",wait_until="domcontentloaded")
        page.locator('a[title^="Component 02"]:visible').first.click()
        page.get_by_role("link",name="Experiment 05").click()
        page.locator("select[name=account_fin]").wait_for()
        dismiss = page.get_by_role("button",name="Dismiss notification")
        while dismiss.is_visible():
            dismiss.click()

        def fill(**values):
            for k,v in values.items():
                page.locator(f"select[name={k}]").select_option(str(v))

        def submit(status,profile):
            with page.expect_response("**/api/component02/experiment-05/assess") as call:
                page.get_by_role("button",name="Preview both pathways").click()
            assert call.value.status==200
            data = call.value.json()
            assert data["assistance"]["status"]==status and data["profile"]["profile_id"]==profile
            expect(page.get_by_role("region",name="Banking assistance result")).to_contain_text(data["assistance"]["reason"])
            expect(page.get_by_role("region",name="Assessment results").locator("svg")).to_have_count(5)
            print(status,profile,data["assistance"]["probability"])

        fill(con1=1,internet_use=0,con9=2,con12=1,account=0,fin2=2,merchantpay_dig=0,
             pay_utilities=2,receive_wages=4,receive_transfers=4,domestic_remittances=3,
             con18=1,con19=1,saved=0,fin24=1,fin24a=1,fin24b=1,account_fin=0)
        page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
        page.screenshot(path=OUT/"questionnaire.png",full_page=True)
        submit("predicted","C02-P02")
        page.get_by_text("Direct K-Means SHAP",exact=False).wait_for()
        page.get_by_text("Assistance SHAP",exact=True).wait_for()
        page.set_viewport_size({"width":1500,"height":3500})
        panel = page.get_by_role("region",name="Experiment 05 results")
        panel.evaluate("node => node.scrollIntoView({block:'center',behavior:'instant'})")
        panel.screenshot(path=OUT/"results.png")
        fill(internet_use=1)
        submit("abstained","C02-P02")
        fill(con1=2,fin11_2=2)
        expect(page.locator("select[name=con19]")).to_have_count(0)
        submit("reported",None)
        fill(account_fin=1,account=1)
        expect(page.locator("select[name=fin11_2]")).to_have_count(0)
        submit("ineligible",None)
        page.get_by_role("link",name="Experiment 04").click()
        expect(page.get_by_text("Customer Financial Inclusion Assessment",exact=True)).to_be_visible()
        assert not errors and not any("/record" in url or "/cases/" in url for url in requests_seen)
        browser.close()


if __name__=="__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    process = subprocess.Popen([sys.executable,"-m","uvicorn","frontend.api.server:app",
        "--port",str(port),"--host","127.0.0.1","--log-level","error"],cwd=ROOT,
        env={**os.environ,"FINSIGHT_DATABASE_URL":"postgresql+psycopg2://127.0.0.1:1/offline"})
    try:
        for _ in range(150):
            try:
                if requests.get(origin+"/api/health",timeout=1).ok:
                    break
            except requests.RequestException:
                time.sleep(.2)
        browser(origin)
    finally:
        process.terminate()
        process.wait(timeout=10)
