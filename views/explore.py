"""Explore: 5 basic + 5 advanced visuals, each with simplified interpretation tooltips, statistical annotations and an SQL preview."""
from __future__ import annotations
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from scipy import stats
from src import common as C

BASE = """FROM fact_cpi f JOIN dim_region r USING (region_id) JOIN dim_item i USING (item_id) JOIN dim_date d USING (date_id)"""


def _tip_over_time(s: pd.DataFrame, region: str) -> str:
    reg = region.split(" (")[0]
    tr = s[s["region_name"] == region]
    if len(tr) < 2:
        return "**Simple read:** Tracks annual price growth against the 2–4% government comfort zone. Pick a later period to inspect year-on-year changes."
    slope = np.polyfit(np.arange(len(tr)), tr["yoy"], 1)[0] * 12
    mean_r, max_r = tr["yoy"].mean(), tr["yoy"].max()
    breach = 100 * (tr["yoy"] > C.TARGET_HI).mean()
    if region == "Philippines":
        return (
            f"**Simple read:** Shows whether yearly inflation stays inside the green 2–4% target band. "
            f"Across this window, national inflation averaged **{mean_r:.1f}%**, peaked at **{max_r:.1f}%**, "
            f"and breached 4% in **{breach:.0f}%** of months at **{slope:+.1f} pts/yr**."
        )
    tn = s[s["region_name"] == "Philippines"]
    diff = mean_r - tn["yoy"].mean() if not tn.empty else 0.0
    cmp_txt = f"{abs(diff):.1f} pts {'higher' if diff >= 0 else 'lower'} than the national average"
    return (
        f"**Simple read:** Compares **{reg}** against the national baseline and the green 2–4% target band. "
        f"**{reg}** averaged **{mean_r:.1f}%**, running **{cmp_txt}**, and breached 4% in **{breach:.0f}%** of months."
    )


def _tip_regions(b: pd.DataFrame, month_label: str) -> str:
    b_val = b.dropna(subset=["yoy"])
    if b_val.empty:
        return f"**Simple read:** Ranks all regions side by side against the 4% ceiling for {month_label}."
    lo, hi = b_val.iloc[0], b_val.iloc[-1]
    spread = hi["yoy"] - lo["yoy"]
    med = b_val["yoy"].median()
    over = int((b_val["yoy"] > C.TARGET_HI).sum())
    return (
        f"**Simple read:** One national number hides wide regional gaps. In **{month_label}**, **{over} of {len(b_val)}** "
        f"regions topped the 4% ceiling, spanning **{spread:.1f} pts** from **{lo['region_short']}** at **{lo['yoy']:.1f}%** "
        f"to **{hi['region_short']}** at **{hi['yoy']:.1f}%** around an **{med:.1f}%** median."
    )


def _tip_weights(w: pd.DataFrame) -> str:
    top3 = w.sort_values("weight", ascending=False).head(3)
    if len(top3) < 2:
        return "**Simple read:** Shows what percentage of a typical household budget goes to each spending group."
    t1, t2 = top3.iloc[0], top3.iloc[1]
    return (
        f"**Simple read:** Longer bars weigh more heavily on family budgets. Just three groups absorb "
        f"**{top3['weight'].sum():.1f}%** of household spending, led by **{t1['label']}** at **{t1['weight']:.1f}%** "
        f"and **{t2['label']}** at **{t2['weight']:.1f}%**, so price shocks here hurt families far more than minor categories."
    )


def _tip_distribution(h_vals: pd.Series, month_label: str) -> str:
    if len(h_vals) < 3:
        return f"**Simple read:** Shows how spread out category price changes are across regions in {month_label}."
    mean_h, med_h, skew_h = h_vals.mean(), h_vals.median(), float(stats.skew(h_vals))
    if skew_h > 0.5:
        shape = "Because the mean sits above the median, a few fast-rising categories pull the average upward."
    elif skew_h < -0.5:
        shape = "Because the mean sits below the median, a few falling categories pull the average down."
    else:
        shape = "Because the mean and median sit close together, price changes are spread evenly across goods."
    return (
        f"**Simple read:** Stacks all **{len(h_vals)}** region-and-group rates in **{month_label}** to test whether inflation is broad or skewed. "
        f"Mean inflation is **{mean_h:.1f}%** vs a **{med_h:.1f}%** median with **{skew_h:+.1f}** skew. {shape}"
    )


def _tip_food_transport(sc_valid: pd.DataFrame, r_val: float, p_val: float, month_label: str) -> str:
    if sc_valid.empty or np.isnan(r_val) or np.isnan(p_val):
        return f"**Simple read:** Tests whether regional food and transport inflation move together in {month_label}."
    f_lo, f_hi = sc_valid["food"].min(), sc_valid["food"].max()
    t_lo, t_hi = sc_valid["transport"].min(), sc_valid["transport"].max()
    if p_val >= 0.05:
        verdict = (
            f"**r = {r_val:.2f}** and **p = {p_val:.3f}** show no statistically significant lockstep across regions. "
            f"Transport ran from **{t_lo:.1f}%** to **{t_hi:.1f}%** nationwide while food ranged from **{f_lo:.1f}%** to **{f_hi:.1f}%**, "
            f"proving fuel relief alone cannot cool regional food hotspots."
        )
    else:
        dir_word = "together" if r_val > 0 else "in opposite directions"
        verdict = (
            f"**r = {r_val:.2f}** with **p = {p_val:.3f}** shows a statistically significant link where regional food "
            f"and transport moved **{dir_word}**, pointing to shared regional cost pressure."
        )
    return f"**Simple read:** Checks whether high-transport regions are also the worst food hotspots in **{month_label}**. {verdict}"


def _tip_heatmap(pv: pd.DataFrame, valid_hm: pd.Series) -> str:
    if pv.empty or valid_hm.empty:
        return "**Simple read:** Maps regional inflation waves over time in teal below 4% and orange-red above 4%."
    hot_pct = 100 * (valid_hm > C.TARGET_HI).mean()
    reg_means = pv.mean(axis=1).dropna()
    hottest = reg_means.idxmax()
    hottest_avg = reg_means.max()
    return (
        f"**Simple read:** Scan left to right to see when inflation waves started and whether regions surged together. "
        f"Teal stays inside the 4% ceiling while orange-red breaches it. Across these **{pv.shape[1]}** months, "
        f"**{hot_pct:.1f}%** of region-months exceeded 4%, with **{hottest}** averaging highest at **{hottest_avg:.1f}%**."
    )


def _tip_treemap(g: pd.DataFrame, month_label: str) -> str:
    valid = g.dropna(subset=["weight", "yoy"])
    if valid.empty:
        return f"Combines household budget share and annual inflation color for {month_label}."
    big = valid.loc[valid["weight"].idxmax()]
    hot = valid.loc[valid["yoy"].idxmax()]
    return (
        f"**Simple read:** Large orange-red tiles hurt household budgets most. In **{month_label}**, **{big['label']}** "
        f"takes the largest spending share at **{big['weight']:.1f}%** running at **{big['yoy']:+.1f}%**, "
        f"while **{hot['label']}** rises fastest at **{hot['yoy']:+.1f}%** on a **{hot['weight']:.1f}%** share."
    )


def _tip_waterfall(gg: pd.DataFrame, head: float, month_label: str) -> str:
    valid = gg.dropna(subset=["contrib"])
    if valid.empty or pd.isna(head):
        return f"**Simple read:** Shows how each spending group's weight times inflation adds up to national headline inflation in {month_label}."
    top3 = [f"**{row['label']}** at **{row['contrib']:+.2f} pts**" for _, row in valid.head(3).iterrows()]
    parts = ", ".join(top3[:-1]) + f", and {top3[-1]}" if len(top3) > 1 else top3[0]
    if head > 0.5:
        share = min(100, 100 * valid.head(3)["contrib"].sum() / head)
        lead = f"Just three categories explain **{share:.0f}%** of headline pressure: {parts}."
    else:
        lead = f"Largest drivers: {parts}."
    return f"**Simple read:** Converts budget math into exact percentage points behind **{month_label}**'s **{head:.1f}%** headline rate. {lead}"


def _tip_corr_matrix(cm: pd.DataFrame, region: str, p0, p1) -> str:
    if cm.shape[0] < 2:
        return "**Simple read:** Shows which spending groups rise and fall together across time."
    upper = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool)).stack()
    if upper.empty:
        return "**Simple read:** Shows which spending groups rise and fall together across time."
    a_code, b_code = upper.abs().idxmax()
    r_best = float(upper.loc[(a_code, b_code)])
    reg = region.split(" (")[0]
    link = "move most closely in tandem" if r_best > 0 else "move most sharply in opposite directions"
    return (
        f"**Simple read:** Dark red cells mark spending groups that surge and cool together, highlighting price spillover across **{reg}**. "
        f"From **{C.fmt_month(p0)}** to **{C.fmt_month(p1)}**, **{C.SHORT[a_code]}** and **{C.SHORT[b_code]}** "
        f"{link} at **r = {r_best:+.2f}**."
    )


def _tip_slope(pairs: list[tuple[str, float, float]], month_label: str) -> str:
    if not pairs:
        return "**Simple read:** Compares each region against 12 months earlier. Pick a later period to inspect full year-over-year lines."
    n_rose = sum(now > old for _, old, now in pairs)
    n_fell = sum(now < old for _, old, now in pairs)
    hi_reg, hi_old, hi_now = max(pairs, key=lambda x: x[2] - x[1])
    lo_reg, lo_old, lo_now = min(pairs, key=lambda x: x[2] - x[1])
    if n_fell == 0:
        move_txt = f"All **{len(pairs)}** regions climbed in red"
    elif n_rose == 0:
        move_txt = f"All **{len(pairs)}** regions cooled in blue"
    else:
        move_txt = f"**{n_rose} of {len(pairs)}** regions climbed in red while **{n_fell}** cooled in blue"
    return (
        f"**Simple read:** Crossing lines reveal sharp momentum shifts over the 12 months ending **{month_label}**. {move_txt}. "
        f"**{hi_reg}** jumped most by **{hi_now - hi_old:+.1f} pts** from **{hi_old:.1f}%** to **{hi_now:.1f}%**, "
        f"whereas **{lo_reg}** shifted **{lo_now - lo_old:+.1f} pts** from **{lo_old:.1f}%** to **{lo_now:.1f}%**."
    )


def render():
    region, (p0, p1) = st.session_state["region"], st.session_state["period"]
    d0, d1 = p0.strftime("%Y-%m-%d"), p1.strftime("%Y-%m-%d")
    month_label = C.fmt_month(p1)
    st.header("Explore the numbers")
    st.caption(f"Region: **{region}** · period {C.fmt_month(p0)} – {month_label} (change in the sidebar). "
               f"Snapshot charts use the last month of the period: **{month_label}**.")
    tb, ta = st.tabs(["Basic views (5)", "Advanced views (5)"])

    with tb:
        c1, c2 = st.columns(2)
        # B1 line: region vs national + trend annotation
        s = C.q("B1 Region vs national inflation", f"""SELECT d.month_start, r.region_name, f.yoy_pct AS yoy {BASE}
            WHERE i.is_headline AND r.region_name IN (?, 'Philippines') AND d.month_start BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
            AND f.yoy_pct IS NOT NULL ORDER BY 1""", region, d0, d1)
        fig = go.Figure(); C.target_band(fig)
        for name, col in [("Philippines", C.BLACK), (region, C.BLUE)]:
            t = s[s["region_name"] == name]
            if t.empty or (name == region and region == "Philippines" and col == C.BLUE):
                continue
            fig.add_scatter(x=t["month_start"], y=t["yoy"], name=name.split(" (")[0], mode="lines", line=dict(color=col, width=2.5),
                            hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra>" + name.split(" (")[0] + "</extra>")
        t = s[s["region_name"] == region]
        if len(t) > 3:
            slope = np.polyfit(np.arange(len(t)), t["yoy"], 1)[0] * 12
            fig.add_annotation(text=f"Trend: {slope:+.1f} pts/yr · mean {t['yoy'].mean():.1f}% · max {t['yoy'].max():.1f}%",
                               xref="paper", yref="paper", x=0.01, y=0.98, showarrow=False, bgcolor="white", font_size=11)
        fig.update_yaxes(ticksuffix="%")
        c1.plotly_chart(C.style(fig, "1 · Inflation over time", 340), width="stretch")
        with c1:
            C.takeaway_tip(_tip_over_time(s, region))
            C.sql_box("B1 Region vs national inflation")

        # B2 bar: regions at snapshot
        b = C.q("B2 Regions at snapshot month", f"""SELECT r.region_short, f.yoy_pct AS yoy {BASE}
            WHERE i.is_headline AND NOT r.is_national AND d.month_start = CAST(? AS DATE) ORDER BY 2""", d1)
        b_valid = b.dropna(subset=["yoy"])
        fig = go.Figure(go.Bar(x=b["yoy"], y=b["region_short"], orientation="h",
                               marker_color=[C.VERMIL if pd.notna(v) and v > C.TARGET_HI else C.BLUE for v in b["yoy"]],
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=C.TARGET_HI, line_dash="dash", annotation_text="4% ceiling")
        if not b_valid.empty:
            fig.add_vline(x=b_valid["yoy"].median(), line_color=C.ORANGE, annotation_text=f"median {b_valid['yoy'].median():.1f}%")
        c2.plotly_chart(C.style(fig, f"2 · Regions, {month_label}", 340, legend=False), width="stretch")
        with c2:
            C.takeaway_tip(_tip_regions(b, month_label))
            C.sql_box("B2 Regions at snapshot month")

        c3, c4 = st.columns(2)
        # B3 weights
        w = C.q("B3 Basket weights", """SELECT i.item_code, i.item_name, w.weight_national AS weight FROM fact_weight w JOIN dim_region r USING (region_id)
            JOIN dim_item i USING (item_id) WHERE r.is_national AND NOT i.is_headline ORDER BY 3""")
        w["label"] = w["item_code"].map(C.SHORT)
        fig = go.Figure(go.Bar(x=w["weight"], y=w["label"], orientation="h", marker_color=C.SKY, hovertemplate="%{y}: %{x:.1f}% of spending<extra></extra>"))
        fig.update_xaxes(ticksuffix="%")
        c3.plotly_chart(C.style(fig, "3 · What households spend on (basket weights)", 360, legend=False), width="stretch")
        with c3:
            C.takeaway_tip(_tip_weights(w))
            C.sql_box("B3 Basket weights")

        # B4 histogram
        h = C.q("B4 Distribution of group inflation", f"""SELECT f.yoy_pct AS yoy {BASE} WHERE NOT i.is_headline AND NOT r.is_national
            AND d.month_start = CAST(? AS DATE)""", d1)
        h_valid = h["yoy"].dropna()
        fig = go.Figure(go.Histogram(x=h_valid, nbinsx=20, marker_color=C.BLUE, hovertemplate="%{x}%: %{y} items<extra></extra>"))
        if not h_valid.empty:
            fig.add_vline(x=h_valid.mean(), line_color=C.VERMIL, annotation_text=f"mean {h_valid.mean():.1f}%")
            fig.add_vline(x=h_valid.median(), line_color=C.ORANGE, line_dash="dash", annotation_text=f"median {h_valid.median():.1f}%")
            fig.add_annotation(text=f"sd {h_valid.std():.1f} · skew {stats.skew(h_valid):+.1f} · n={len(h_valid)}", xref="paper", yref="paper", x=0.99, y=0.97, showarrow=False, xanchor="right", yanchor="top")
        c4.plotly_chart(C.style(fig, f"4 · How spread out are price changes? ({month_label})", 360, legend=False), width="stretch")
        with c4:
            C.takeaway_tip(_tip_distribution(h_valid, month_label))
            C.sql_box("B4 Distribution of group inflation")

        # B5 scatter food vs transport
        sc = C.q("B5 Food vs transport inflation", f"""SELECT r.region_short,
            max(CASE WHEN i.item_code='01' THEN f.yoy_pct END) AS food, max(CASE WHEN i.item_code='07' THEN f.yoy_pct END) AS transport
            {BASE} WHERE NOT r.is_national AND d.month_start = CAST(? AS DATE) GROUP BY 1""", d1)
        sc_valid = sc.dropna(subset=["food", "transport"])
        if len(sc_valid) >= 3:
            r_, p_ = stats.pearsonr(sc_valid["food"], sc_valid["transport"])
            m, b0 = np.polyfit(sc_valid["food"], sc_valid["transport"], 1)
            xs = np.linspace(sc_valid["food"].min(), sc_valid["food"].max(), 2)
            # Name only the stand-out regions (furthest from the fit, plus the extremes) so labels never pile up
            # on narrow screens; every point still shows its name on hover.
            resid = (sc_valid["transport"] - (m * sc_valid["food"] + b0)).abs()
            keep = set(resid.nlargest(5).index) | {sc_valid["food"].idxmin(), sc_valid["food"].idxmax(), sc_valid["transport"].idxmin(), sc_valid["transport"].idxmax()}
            labels = [n if i in keep else "" for i, n in zip(sc_valid.index, sc_valid["region_short"])]
            stat_title = f"5 · Do food and transport prices move together? ({month_label}) · r = {r_:.2f}, p = {p_:.3f} · hover a dot for its region"
        else:
            r_, p_, xs, m, b0, labels = np.nan, np.nan, np.array([]), 0.0, 0.0, []
            stat_title = f"5 · Do food and transport prices move together? ({month_label})"
        fig = go.Figure(go.Scatter(x=sc_valid["food"], y=sc_valid["transport"], mode="markers+text", text=labels, customdata=sc_valid["region_short"],
                                   textposition=C.label_positions(sc_valid["food"], sc_valid["transport"]) if not sc_valid.empty else "top center",
                                   textfont_size=11, marker=dict(size=11, color=C.BLUE), hovertemplate="%{customdata}<br>Food %{x:.1f}% · Transport %{y:.1f}%<extra></extra>"))
        if len(xs):
            fig.add_scatter(x=xs, y=m * xs + b0, mode="lines", line=dict(color=C.VERMIL, dash="dash"), name="fit", hoverinfo="skip")
        fig.update_xaxes(title="Food inflation %"); fig.update_yaxes(title="Transport inflation %")
        st.plotly_chart(C.style(fig, stat_title, 420, legend=False), width="stretch")
        C.takeaway_tip(_tip_food_transport(sc_valid, r_, p_, month_label))
        C.sql_box("B5 Food vs transport inflation")

    with ta:
        # A1 heatmap region x month (<=36 months)
        lo = max(p0, p1 - pd.DateOffset(months=35)).strftime("%Y-%m-%d")
        hm = C.q("A1 Region × month heatmap", f"""SELECT r.region_short, d.month_start, f.yoy_pct AS yoy {BASE}
            WHERE i.is_headline AND NOT r.is_national AND d.month_start BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)""", lo, d1)
        pv = hm.pivot(index="region_short", columns="month_start", values="yoy")
        if not pv.empty:
            pv = pv.loc[pv.iloc[:, -1].sort_values(na_position="first").index]
        fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale=C.DIVERGING, zmid=C.TARGET_HI,
                                   colorbar=dict(title="% yoy"), hovertemplate="%{y} · %{x|%b %Y}: %{z:.1f}%<extra></extra>"))
        st.plotly_chart(C.style(fig, "6 · Heatmap: which regions ran hot, and when (blue below the 4% ceiling, red above)", 460, legend=False), width="stretch")
        C.takeaway_tip(_tip_heatmap(pv, hm["yoy"].dropna()))
        C.sql_box("A1 Region × month heatmap")

        a, b_ = st.columns(2)
        # A2 treemap
        g = C.q("A2 Treemap weights × inflation", f"""SELECT i.item_code, w.weight_national AS weight, f.yoy_pct AS yoy
            {BASE} JOIN fact_weight w USING (region_id, item_id) WHERE r.is_national AND NOT i.is_headline AND d.month_start = CAST(? AS DATE)""", d1)
        g["label"] = g["item_code"].map(C.SHORT)
        fig = go.Figure(go.Treemap(labels=g["label"], parents=[""] * len(g), values=g["weight"], customdata=g["yoy"],
                                   marker=dict(colors=g["yoy"], colorscale=C.DIVERGING, cmid=C.TARGET_HI, colorbar=dict(title="% yoy")),
                                   texttemplate="%{label}<br>%{customdata:+.1f}%", hovertemplate="%{label}<br>Share %{value:.1f}% · Inflation %{customdata:+.1f}%<extra></extra>"))
        a.plotly_chart(C.style(fig, "7 · Treemap: size = share of spending, colour = inflation", 420, legend=False), width="stretch")
        with a:
            C.takeaway_tip(_tip_treemap(g, month_label))
            C.sql_box("A2 Treemap weights × inflation")

        # A3 waterfall: contribution to national inflation
        g["contrib"] = g["weight"] / 100 * g["yoy"]
        head_df = C.q("A3 National headline", f"""SELECT f.yoy_pct AS yoy {BASE} WHERE r.is_national AND i.is_headline AND d.month_start = CAST(? AS DATE)""", d1)
        head = float(head_df["yoy"].iloc[0]) if not head_df.empty and pd.notna(head_df["yoy"].iloc[0]) else np.nan
        gg = g.sort_values("contrib", ascending=False)
        resid = (head - gg["contrib"].sum()) if pd.notna(head) else 0.0
        fig = go.Figure(go.Waterfall(x=[C.wrap_label(l_) for l_ in list(gg["label"]) + ["Rounding / weight drift", "National inflation"]],
                                     y=list(gg["contrib"]) + [resid, 0], measure=["relative"] * (len(gg) + 1) + ["total"],
                                     increasing=dict(marker_color=C.VERMIL), decreasing=dict(marker_color=C.BLUE), totals=dict(marker_color=C.BLACK),
                                     hovertemplate="%{x}: %{y:+.2f} pts<extra></extra>"))
        fig.update_xaxes(tickangle=-90, tickfont_size=11); fig.update_yaxes(title="percentage points")
        b_.plotly_chart(C.style(fig, f"8 · Waterfall: who contributes to national inflation ({month_label})", 420, legend=False), width="stretch")
        with b_:
            C.takeaway_tip(_tip_waterfall(gg, head, month_label))
            C.sql_box("A3 National headline")

        c, d = st.columns(2)
        # A4 correlation of groups over time, computed in SQL
        co = C.q("A4 Correlation of group inflation", f"""WITH x AS (SELECT i.item_code, d.month_start, f.yoy_pct AS yoy {BASE}
              WHERE r.region_name = ? AND NOT i.is_headline AND f.yoy_pct IS NOT NULL AND d.month_start BETWEEN CAST(? AS DATE) AND CAST(? AS DATE))
            SELECT a.item_code AS a, b.item_code AS b, corr(a.yoy, b.yoy) AS r FROM x a JOIN x b USING (month_start) GROUP BY 1, 2""", region, d0, d1)
        cm = co.pivot(index="a", columns="b", values="r"); lab = [C.SHORT[c_] for c_ in cm.index]
        fig = go.Figure(go.Heatmap(z=cm.values, x=lab, y=lab, colorscale=C.DIVERGING, zmin=-1, zmax=1, zmid=0, colorbar=dict(title="r"),
                                   hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>"))
        fig.update_layout(yaxis_autorange="reversed"); fig.update_xaxes(showticklabels=False); fig.update_yaxes(tickfont_size=11)
        c.plotly_chart(C.style(fig, "9 · Which groups rise and fall together? (correlation; columns follow the same order as rows, hover for names)", 440, legend=False), width="stretch")
        with c:
            C.takeaway_tip(_tip_corr_matrix(cm, region, p0, p1))
            C.sql_box("A4 Correlation of group inflation")

        # A5 slope chart then vs now
        old = (p1 - pd.DateOffset(months=12)).strftime("%Y-%m-%d")
        sl = C.q("A5 Slope chart (a year ago vs now)", f"""SELECT r.region_short, d.month_start, f.yoy_pct AS yoy {BASE} WHERE i.is_headline AND NOT r.is_national
            AND d.month_start IN (CAST(? AS DATE), CAST(? AS DATE))""", old, d1)
        fig = go.Figure()
        pairs: list[tuple[str, float, float]] = []
        for reg_, t in sl.groupby("region_short"):
            t = t.sort_values("month_start").dropna(subset=["yoy"])
            if len(t) < 2: continue
            y_old, y_now = float(t["yoy"].iloc[0]), float(t["yoy"].iloc[1])
            pairs.append((reg_, y_old, y_now))
            up = y_now > y_old
            fig.add_scatter(x=["A year earlier", "Now"], y=[y_old, y_now], mode="lines+markers", name=reg_, line=dict(color=C.VERMIL if up else C.BLUE, width=1.8),
                            hovertemplate=reg_ + ": %{y:.1f}%<extra></extra>")
        fig.add_hrect(y0=C.TARGET_LO, y1=C.TARGET_HI, fillcolor=C.GREEN, opacity=0.1, line_width=0)
        d.plotly_chart(C.style(fig, "10 · Slope chart: each line is a region (red = rose, blue = fell)", 440, legend=False), width="stretch")
        with d:
            C.takeaway_tip(_tip_slope(pairs, month_label))
            C.sql_box("A5 Slope chart (a year ago vs now)")
