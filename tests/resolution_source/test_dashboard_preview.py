"""Offline dashboard reads through the research and resolution-source policies."""

import pytest

from metaculus_bot.research.fetch_ladder import classify
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.policy import GAP_FILL_FETCH_POLICY, RESOLUTION_SOURCE_POLICY

_URL = "https://station.example.org/current"
_CONDITIONS = (
    """
<div class="pageheader">Summit, Greenland Current Meteorology</div>
<h3>Latest Conditions</h3>
<p><span>2026-12-19 04:05:00 UTC (2026-12-19 02:05:00 LST)</span></p>
<div class="row">
"""
    + "".join(
        f'<div class="col-sm"><p>{label}</p><div><canvas></canvas><br><span>{value}</span></div></div>'
        for label, value in [
            ("Temperature", "-45.75 &deg;C"),
            ("Dew Point", "-50.81 &deg;C"),
            ("Pressure", "656.70 mbar"),
            ("Wind Speed", "6.80 m/s"),
            ("Wind Direction", "51.3 &deg;"),
        ]
    )
    + """
</div>
<h3>Last 72 Hours of Data</h3><p>Plot interactions</p>
<h3>Additional meteorology for Summit</h3>
<p>This link will take you to the meteorology section of the GML IADV application.  Hit your 'back' button to return here.</p>
"""
)


class TestDashboardPreview:
    @pytest.mark.parametrize("policy", [GAP_FILL_FETCH_POLICY, RESOLUTION_SOURCE_POLICY])
    @pytest.mark.parametrize(
        ("html", "fields"),
        [
            (f"<main>{_CONDITIONS}</main>", ("04:05:00", "Temperature", "-45.75 °C", "656.70")),
            ("<table><tr><th>Visitors</th><td>318</td></tr></table>", ("Visitors", "318")),
            ("<dl><dt>Status</dt><dd>Operational</dd></dl>", ("Status", "Operational")),
            ("<p>Status: Operational</p>", ("Status", "Operational")),
            ("<div>Reservoir level: 318</div>", ("Reservoir level", "318")),
            ("<div><span>Visitors</span><span>318</span></div>", ("Visitors", "318")),
            (
                "<pre>date,count\n" + "".join(f"2026-12-{i:02},317\n" for i in range(1, 30)) + "</pre>",
                ("date,count", "2026-12-29,317"),
            ),
            ("<div>Water level: 3.42 m</div>", ("Water level", "3.42 m")),
            ("<pre>date,count\n2026-12-19,317</pre>", ("date,count", "2026-12-19,317")),
        ],
    )
    async def test_retained_data(self, policy, html, fields):
        body = f"<html><body>{html}</body></html>".encode()
        result = await classify.read_retained(body, _URL, "text/html", LadderContext(policy=policy))
        assert result.status == "success"
        for field in fields:
            assert field in result.text

    @pytest.mark.parametrize(
        "html",
        [
            "<nav><table><tr><td>Page</td><td>2</td></tr></table></nav>",
            "<table><tr><td><a href='/'>Home</a></td><td><a href='/2026'>2026</a></td></tr></table>",
            "<footer>Copyright: 2026</footer>",
            "<p>404 Error</p>",
            "<p>2026 News</p>",
            "<table><tr><td>Page</td><td>2</td></tr></table>",
            "<div>Page: 2</div>",
            "<ul>" + "<li>2026 Archive</li>" * 40 + "</ul>",
            "<ul>" + "<li>Annual report for 2026</li>" * 40 + "</ul>",
        ],
    )
    async def test_navigation_is_not_data(self, html):
        result = await classify.read_retained(
            f"<html><body>{html}</body></html>".encode(),
            _URL,
            "text/html",
            LadderContext(policy=RESOLUTION_SOURCE_POLICY),
        )
        assert not result.text
        assert result.status != "success"
