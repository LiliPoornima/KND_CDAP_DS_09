"""Run after npm run build. Serve the built SPA and Experiment 04 API via TestClient."""
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright, expect

from frontend.api.server import app

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"outputs/financial_inclusion/experiment_04/batch05"
BASE = "/api/component02/experiment-04"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    client = TestClient(app)
    requests = []
    connected = False
    synthetic = dict(case_id=7, applicant_reference="APP-2026-0418", applicant_name="Sample Applicant",
                     assessments={}, status="In Review")

    def dispatch(route):
        req = route.request
        url = urlsplit(req.url)
        path = url.path
        if url.hostname != "localhost":
            return route.abort()
        if path.startswith("/api/banking/"):
            if path.endswith("/status"):
                return route.fulfill(json={"connected":connected})
            if path.startswith("/api/banking/cases"):
                return route.fulfill(json={"cases":[synthetic], "case":synthetic})
            return route.fulfill(status=503, json={"detail":"PostgreSQL unavailable"})
        if path.startswith("/api/") and not path.startswith(BASE):
            return route.fulfill(status=404,json={})
        response = client.request(req.method,path,content=req.post_data_buffer,
                                  headers={"content-type":"application/json"})
        if path.startswith(BASE):
            requests.append((path,response.status_code,response.json()))
        route.fulfill(status=response.status_code,body=response.content,
                      content_type=response.headers.get("content-type","application/octet-stream"))

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width":1500,"height":980}, reduced_motion="reduce")
        page.set_default_timeout(6000)
        page.route("**/*",dispatch)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto("http://localhost/dashboard")
        page.wait_for_url("**/?signin=1")
        # Existing demo fixture only. Exercise the login form, never inject a signed-in session.
        form = page.locator("form").filter(has=page.locator("input[type=password]")).first
        form.locator("button[type=submit]").click()
        page.wait_for_url("**/dashboard")
        link = page.locator('a[title="Component 02 · Inclusion"]:visible').first
        link.wait_for()
        dismiss = page.get_by_role("button",name="Dismiss notification")
        while dismiss.is_visible():
            dismiss.click()
        page.screenshot(path=OUT/"dashboard.png")
        link.click()
        page.locator("select[name=con1]").wait_for()
        expect(page.locator("select[name=con9]")).to_have_count(0)

        def fill(values):
            for key, code in values.items():
                page.locator(f"select[name={key}]").select_option(str(code))

        def preview(expected):
            page.get_by_role("button",name="Preview assessment").click()
            panel = page.get_by_role("region",name="Assessment results")
            panel.wait_for()
            path,status,data = requests[-1]
            assert path.endswith("/assess") and status==200 and data["profile_id"] == expected, data.get("profile_id")
            expect(panel.locator("svg")).to_have_count(5)
            if expected:
                expect(panel).to_contain_text(data["profile_name"])
                expect(panel).to_contain_text("raw class logit")
                for key in data["top_gaps"]:
                    expect(panel).to_contain_text(f"{data['dimensions'][key]['gap']:.1f} points below reference")
                for item in data["recommendations"]:
                    expect(panel).to_contain_text(item["action"])
            return panel

        fill(dict(con1=1,internet_use=1,con9=1,con12=1,account=1,fin2=1,merchantpay_dig=1,
                  pay_utilities=1,receive_wages=1,receive_transfers=1,domestic_remittances=1,
                  con18=1,con19=1,saved=1,fin24=1,fin24a=3,fin24b=4))
        page.evaluate("window.scrollTo(0,0)")
        page.wait_for_timeout(400)
        page.screenshot(path=OUT/"questionnaire.png",full_page=True)
        preview("C02-P03")
        fill(dict(con18=2))
        expect(page.locator("select[name=con19]")).to_have_count(0)
        preview("C02-P01")
        fill(dict(account=0))
        expect(page.get_by_role("button",name="Preview assessment")).to_be_disabled()
        fill(dict(fin2=2,merchantpay_dig=0,pay_utilities=2,receive_wages=2,receive_transfers=4,
                  domestic_remittances=3,saved=0,fin24=7,fin24b=1))
        expect(page.locator("select[name=fin24a]")).to_have_count(0)
        preview("C02-P00")
        fill(dict(con18=1,con19=1))
        panel = preview("C02-P02")
        page.set_viewport_size({"width":1500,"height":1850})
        panel.evaluate("node => node.scrollIntoView({block:'center', behavior:'instant'})")
        panel.screenshot(path=OUT/"results.png")
        fill(dict(con1=2))
        panel = preview(None)
        expect(panel).to_contain_text("Full profile unavailable")
        panel.evaluate("node => node.scrollIntoView({block:'center', behavior:'instant'})")
        panel.screenshot(path=OUT/"partial.png")
        assert not page.get_by_text("Continue to Step 3",exact=True).count()
        connected = True
        page.reload()
        page.get_by_role("checkbox",name="Record against",exact=False).check()
        save = page.get_by_role("button",name="Assess and record Step 2")
        save.wait_for()
        fill(dict(con1=1))
        save.click()
        expect(page.get_by_role("alert")).to_contain_text("Recording unavailable")
        assert requests[-1][:2] == (BASE+"/cases/7/record",503)
        page.set_viewport_size({"width":1500,"height":980})
        page.get_by_role("alert").evaluate("node => node.scrollIntoView({block:'center', behavior:'instant'})")
        page.screenshot(path=OUT/"recording-blocked.png")
        assert not page.get_by_text("Continue to Step 3",exact=True).count()
        assert not errors, errors
        browser.close()
        print("Passed local login, dashboard, Step 2, all profiles, routing, partial and blocked recording.")


if __name__ == "__main__":
    main()
