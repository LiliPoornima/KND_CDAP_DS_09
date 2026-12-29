"""Tests for the Credit Risk page and its cross-country tab."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from frontend.components import credit_risk_cross_country as cross_country


PAGE = Path(__file__).resolve().parents[3] / "frontend" / "pages" / "1_Credit_Risk.py"
TAB_SCRIPT = (
    "from frontend.components.credit_risk_cross_country import "
    "render_cross_country_results\nrender_cross_country_results()"
)


def test_tab_shows_all_sections_for_every_model():
    app = AppTest.from_string(TAB_SCRIPT, default_timeout=60).run()

    assert not app.exception
    assert len(app.subheader) == 4
    assert len(app.get("plotly_chart")) == 7
    for model in app.selectbox[0].options:
        app.selectbox[0].set_value(model).run()
        assert not app.exception


def test_charts_show_the_saved_values():
    tables, missing = cross_country._load_results()
    assert not missing
    metrics = tables["metrics"].query("model == 'LightGBM'")
    figure = cross_country._ranking_chart(metrics)
    unseen = next(
        trace for trace in figure.data
        if trace.name == cross_country.SCENARIOS["unseen_country"]
    )
    expected = metrics.query("scenario == 'unseen_country'").set_index("country")

    assert list(unseen.y) == expected.loc[["EST", "FIN", "ESP"], "roc_auc"].tolist()


def test_missing_results_are_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(cross_country, "RESULTS_ROOT", tmp_path)
    app = AppTest.from_string(TAB_SCRIPT, default_timeout=60).run()

    assert not app.exception
    assert "not been generated" in app.info[0].value


def test_credit_risk_page_opens_with_the_new_tab():
    app = AppTest.from_file(str(PAGE), default_timeout=180).run()

    assert not app.exception
    assert "Cross-country study" in [tab.label for tab in app.tabs]
