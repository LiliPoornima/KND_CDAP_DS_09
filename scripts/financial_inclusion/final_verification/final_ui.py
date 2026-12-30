"""Run against npm run dev. Synthetic preview only, never submit a case."""
import json
import requests
from playwright.sync_api import expect, sync_playwright
from .workflow import BASE, OUT

DEST=OUT/"pathway_01"
ORIGIN="http://localhost:5173"


def main():
    DEST.mkdir(exist_ok=True)
    forms=[]
    for origin in ("http://127.0.0.1:8000",ORIGIN):
        r=requests.get(origin+BASE+"/form",timeout=10)
        assert r.status_code==200 and r.headers["Content-Type"].startswith("application/json")
        forms.append(r.json())
    fields=forms[0]["fields"]
    assert forms[0]==forms[1] and len(fields)==17
    dims=list(dict.fromkeys(f["dimension"] for f in fields.values()))
    tests=[]
    errors=[]
    writes=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch()
        page=browser.new_page(viewport={"width":1500,"height":980})
        page.set_default_timeout(12000)
        page.on("pageerror",lambda err: errors.append(str(err)))
        page.on("request",lambda req:writes.append(req.url) if req.method in ("POST","PUT","PATCH","DELETE") else None)
        page.goto(ORIGIN+"/dashboard",wait_until="domcontentloaded")
        page.locator("form:has(input[type=password]) button[type=submit]").first.click()
        page.wait_for_url("**/dashboard")
        page.locator('a[title^="Component 02"]:visible').first.click()
        submit=page.get_by_role("button",name="Preview inclusion assessment")
        submit.wait_for()
        dismiss=page.get_by_role("button",name="Dismiss notification")
        while dismiss.is_visible():
            dismiss.click()
        progress=page.get_by_text("0 of 3 Completed",exact=False)
        assert progress.count()
        panel=page.get_by_role("region",name="Assessment results")
        high=dict.fromkeys(fields,1)
        high.update(fin24a=3,fin24b=4)
        low=dict(high,account=0,fin2=2,merchantpay_dig=0,pay_utilities=2,receive_wages=4,
                 receive_transfers=4,domestic_remittances=3,con9=2,internet_use=0,saved=0,fin24a=1,fin24b=1)
        near=dict(high,internet_use=0,con9=2,con12=2,fin2=2,receive_transfers=2,
                  domestic_remittances=2,saved=0,fin24a=1,fin24b=1)

        def run(label,answers,expected):
            for key,spec in fields.items():
                field=page.locator(f"select[name={key}]")
                visible=all(answers.get(k) in codes for k,codes in spec["show_if"].items())
                assert field.count()==int(visible),key
                if visible:
                    field.select_option(str(answers.get(key,"")))
            assert not page.locator("select[name=account_fin], select[name=fin11_2]").count()
            if label=="connected":
                page.set_viewport_size({"width":1500,"height":2600})
                page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
                page.locator("form:has(select[name=con1])").screenshot(path=DEST/"form.png")
                page.screenshot(path=DEST/"officer_page.png")
                page.set_viewport_size({"width":1500,"height":980})
            with page.expect_response("**"+BASE+"/assess") as call:
                submit.click()
            response=call.value
            body=response.request.post_data_json
            assert set(body)=={"version","answers"}
            if label=="conflict":
                assert response.status==422
                page.get_by_role("alert").first.wait_for()
                assert not panel.count()
                return
            assert response.status==200
            p=response.json()["profile"]
            assert p["profile_id"]==expected and p["recorded"] is False
            panel.wait_for()
            text=panel.inner_text()
            assert (p["profile_name"] or "Full profile unavailable") in text
            assert "Banking assistance" not in text and progress.count()
            gauges=panel.locator("svg")
            expect(gauges).to_have_count(5)
            for i,d in enumerate(dims):
                gauge=gauges.nth(i)
                assert gauge.get_attribute("aria-label").startswith(d)
                value=gauge.locator("text").text_content()
                record=p["dimensions"][d]
                assert f"Reference {record['reference']:.1f}" in text
                if record["points"] is None:
                    assert value=="—" and record["gap"] is None
                else:
                    assert abs(float(value)-record["points"])<=.05001
                for item in record["evidence"]:
                    assert item in text
            for d in p["top_gaps"]:
                assert f"{d} · {p['dimensions'][d]['gap']:.1f} points below reference" in text
            for action in p["recommendations"]:
                assert action["action"] in text
            direct=p["direct"]
            if expected:
                assert direct["assigned"]==expected and direct["alternative_name"] in text
                assert ("Close profile boundary" in text)==direct["close"]
                if label=="boundary":
                    assert direct["close"]
                details=panel.locator("summary")
                details.click()
                expanded=panel.inner_text()
                for v in [direct["base"],direct["margin"],*direct["contributions"].values()]:
                    assert f"{v:.4f}" in expanded
                if label=="connected":
                    panel.locator("details").screenshot(path=DEST/"technical.png")
                details.click()
            else:
                assert direct is None and "Direct K-Means SHAP" not in text
                if label=="phone_free":
                    assert "Without a personal mobile phone" in text and "Skipped by questionnaire routing" in text
                if label=="missing":
                    assert all(k in text for k in ["Unanswered","Unknown","Declined"])
            if label in ("connected","phone_free","boundary","missing"):
                page.set_viewport_size({"width":1500,"height":3400})
                panel.screenshot(path=DEST/(label+".png"))
                page.set_viewport_size({"width":1500,"height":980})
            tests.append(dict(label=label,request=body,profile=expected,top=p["top_gaps"],
                              direct=direct,dimensions=p["dimensions"],actions=p["recommendations"]))
            print(label,expected,flush=True)

        run("broad",high,"C02-P03")
        run("protected_skip",dict(high,con18=2),"C02-P01")
        run("multiple",dict(low,con18=2),"C02-P00")
        run("connected",low,"C02-P02")
        run("boundary",near,"C02-P03")
        run("phone_free",dict(low,con1=2),None)
        missing=dict(low,fin2=3,con18=9)
        del missing["fin24b"]
        run("missing",missing,None)
        run("conflict",dict(high,account=0),None)
        page.get_by_text("Research comparison",exact=False).first.click()
        page.get_by_role("link",name="Experiment 05").click()
        page.locator("select[name=account_fin]").wait_for()
        page.get_by_role("link",name="Experiment 04").click()
        page.get_by_role("button",name="Preview assessment").wait_for()
        page.get_by_role("link",name="Inclusion assessment",exact=True).click()
        submit.wait_for()
        assert not errors and not any("/cases/" in url or "/record" in url for url in writes)
        (DEST/"verification.json").write_text(json.dumps(dict(scenarios=tests,conflict=422,
            comparison_navigation=True,progress_unchanged=True,case_writes=0),indent=2),encoding="utf8")
        browser.close()


if __name__=="__main__":
    main()
