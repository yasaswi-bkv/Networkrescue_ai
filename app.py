"""
NetRescue AI - Autonomous Internet Outage Detection and Intelligent Recovery
============================================================================
Main Streamlit entrypoint connecting the simulation engine, Plotly charts,
interactive failure controls, cascading failure engine, and SQLite history.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.analytics import (
    build_bandwidth_pie_chart,
    build_cascading_trend_chart,
    build_comparison_bar_chart,
    build_history_trend_chart,
    build_latency_failed_chart,
    build_link_utilization_chart,
    build_traffic_distribution_chart,
)
from components.dashboard import (
    inject_theme,
    render_banner,
    render_kpi_card,
    render_status_strip,
)
from components.network_map import build_network_figure
from database.storage import clear_history, init_db, load_history_df, save_simulation_run
from engine.cascading import run_cascading_simulation
from engine.evaluation import compare_algorithms
from engine.failure import (
    FailureState,
    apply_failure_state,
    build_scenario,
    detect_affected_services,
    fail_link,
    fail_router,
    reduce_link_bandwidth,
    restore_failure_state,
    restore_link,
)
from engine.network import (
    build_network,
    clone_network,
    get_edge_key,
    get_link_summary_df,
    get_network_stats,
    get_router_summary_df,
    load_network_config,
)
from engine.traffic import (
    TrafficRequest,
    generate_random_traffic,
    load_default_traffic,
    traffic_to_dataframe,
)

# ---------------------------------------------------------------------------
# Page configuration & theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NetRescue AI | Network Resilience Simulator",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()


# ---------------------------------------------------------------------------
# Session state initialization & simulation runner
# ---------------------------------------------------------------------------
def _init_state() -> None:
    if "config" not in st.session_state:
        st.session_state.config = load_network_config()
    if "healthy_graph" not in st.session_state:
        st.session_state.healthy_graph = build_network(st.session_state.config)
    if "failure_state" not in st.session_state:
        st.session_state.failure_state = restore_failure_state()
    if "traffic_scale" not in st.session_state:
        st.session_state.traffic_scale = 1.0
    if "include_surge" not in st.session_state:
        st.session_state.include_surge = False
    if "custom_traffic" not in st.session_state:
        st.session_state.custom_traffic = []
    if "base_requests" not in st.session_state:
        st.session_state.base_requests = load_default_traffic(
            st.session_state.config, scale=1.0, include_emergency_surge=False
        )
    if "active_scenario_name" not in st.session_state:
        st.session_state.active_scenario_name = "Healthy Baseline"
    if "weights" not in st.session_state:
        st.session_state.weights = {
            "w_lat": 1.0,
            "w_cong": 2.5,
            "w_hop": 0.25,
            "congestion_threshold": 0.80,
        }
    if "db_ready" not in st.session_state:
        st.session_state.db_ready = init_db()
    if "session_history" not in st.session_state:
        st.session_state.session_history = []
    if "cascade_result" not in st.session_state:
        st.session_state.cascade_result = None
    if "comparison" not in st.session_state:
        _recompute_simulation()


def _get_current_requests() -> list[TrafficRequest]:
    return list(st.session_state.base_requests) + list(st.session_state.custom_traffic)


def _get_disrupted_graph():
    g = clone_network(st.session_state.healthy_graph)
    return apply_failure_state(g, st.session_state.failure_state)


def _recompute_simulation() -> None:
    """Re-run both Baseline Dijkstra and NetRescue AI on identical current state."""
    w = st.session_state.weights
    reqs = _get_current_requests()
    st.session_state.comparison = compare_algorithms(
        healthy_graph=st.session_state.healthy_graph,
        failure_state=st.session_state.failure_state,
        requests=reqs,
        w_lat=w["w_lat"],
        w_cong=w["w_cong"],
        w_hop=w["w_hop"],
        congestion_threshold=w["congestion_threshold"],
    )


def _reset_all() -> None:
    """Restore healthy network topology, clear failures, and reset default traffic."""
    st.session_state.healthy_graph = build_network(st.session_state.config)
    st.session_state.failure_state = restore_failure_state()
    st.session_state.traffic_scale = 1.0
    st.session_state.include_surge = False
    st.session_state.custom_traffic = []
    st.session_state.base_requests = load_default_traffic(
        st.session_state.config, scale=1.0, include_emergency_surge=False
    )
    st.session_state.active_scenario_name = "Healthy Baseline"
    st.session_state.cascade_result = None
    _recompute_simulation()


def _describe_failure_type(state: FailureState) -> str:
    parts = []
    if state.failed_links:
        parts.append("Link Failure")
    if state.failed_routers:
        parts.append("Router Failure")
    if state.bandwidth_reductions:
        parts.append("Bandwidth Reduction")
    if not parts:
        return "None (Healthy)"
    return " + ".join(parts)


def _save_current_run() -> str:
    """Save the current comparison metrics to SQLite (and session fallback)."""
    comp = st.session_state.comparison
    state: FailureState = st.session_state.failure_state
    failure_type = _describe_failure_type(state)
    params = {
        "traffic_scale": st.session_state.traffic_scale,
        "include_surge": st.session_state.include_surge,
        "failed_links": [f"{a}-{b}" for a, b in sorted(state.failed_links)],
        "failed_routers": sorted(state.failed_routers),
        "bandwidth_reductions": {
            f"{a}-{b}": f for (a, b), f in sorted(state.bandwidth_reductions.items())
        },
        "weights": st.session_state.weights,
    }
    row_id = save_simulation_run(
        scenario_name=st.session_state.active_scenario_name,
        failure_type=failure_type,
        parameters=params,
        baseline_metrics=comp["baseline_metrics"],
        proposed_metrics=comp["proposed_metrics"],
    )
    if row_id is not None:
        return f"Saved simulation run #{row_id} to SQLite history."

    # Graceful session fallback if disk is read-only
    st.session_state.session_history.append(
        {
            "ID": len(st.session_state.session_history) + 1,
            "Scenario": st.session_state.active_scenario_name,
            "Failure Type": failure_type,
            "Availability (%)": comp["proposed_metrics"]["network_availability_pct"],
            "Baseline Delivery (%)": comp["baseline_metrics"]["traffic_delivery_pct"],
            "NetRescue Delivery (%)": comp["proposed_metrics"]["traffic_delivery_pct"],
            "Baseline Critical (%)": comp["baseline_metrics"]["priority_stats"]["Critical"]["delivery_pct"],
            "NetRescue Critical (%)": comp["proposed_metrics"]["priority_stats"]["Critical"]["delivery_pct"],
            "Baseline Failed": comp["baseline_metrics"]["failed_requests"],
            "NetRescue Failed": comp["proposed_metrics"]["failed_requests"],
            "Baseline Latency (ms)": comp["baseline_metrics"]["avg_latency_ms"],
            "NetRescue Latency (ms)": comp["proposed_metrics"]["avg_latency_ms"],
            "Peak Util (%)": comp["proposed_metrics"]["peak_link_utilization_pct"],
            "Rerouted": comp["proposed_metrics"]["rerouted_requests"],
            "Recovery Time (ms)": comp["proposed_metrics"]["recovery_time_ms"],
        }
    )
    return "Saved run to session history (SQLite unavailable in this environment)."


def _apply_preset_scenario(scenario: dict) -> None:
    tmp_graph = clone_network(st.session_state.healthy_graph)
    state, reqs = build_scenario(tmp_graph, scenario, st.session_state.config)
    st.session_state.failure_state = state
    st.session_state.traffic_scale = float(scenario.get("traffic_scale", 1.0))
    st.session_state.include_surge = bool(scenario.get("extra_emergency_traffic", False))
    st.session_state.base_requests = reqs
    st.session_state.custom_traffic = []
    st.session_state.active_scenario_name = scenario["name"]
    st.session_state.cascade_result = None
    _recompute_simulation()


def _link_options(graph) -> list[str]:
    return [
        f"{a}-{b}"
        for a, b in sorted({get_edge_key(u, v) for u, v in graph.edges()})
    ]


def _parse_link(label: str) -> tuple[str, str]:
    a, b = label.split("-", 1)
    return a.strip(), b.strip()


# ---------------------------------------------------------------------------
# Sidebar navigation & global controls
# ---------------------------------------------------------------------------
_init_state()

PAGES = [
    "📊 Overview Dashboard",
    "🗺️ Network Topology",
    "⚡ Failure Simulation",
    "🧠 Intelligent Recovery",
    "🚦 Traffic Management",
    "📈 Performance Comparison",
    "🗂️ Simulation History",
    "ℹ️ About Project",
]

with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.4rem 0 0.8rem 0;">
            <div style="font-size:1.35rem;font-weight:800;color:#22d3ee;">🛡️ NetRescue AI</div>
            <div style="font-size:0.78rem;color:#94a3b8;">Autonomous Outage Survival & Network Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selected_page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()

    state: FailureState = st.session_state.failure_state
    st.caption(f"**Active Scenario:** {st.session_state.active_scenario_name}")
    render_status_strip(
        len(state.failed_links),
        len(state.failed_routers),
        len(state.bandwidth_reductions),
        len(st.session_state.comparison["proposed"]["congested_edges"]),
    )
    st.markdown("")

    new_scale = st.slider(
        "Traffic Demand Scale",
        min_value=0.5,
        max_value=2.0,
        value=float(st.session_state.traffic_scale),
        step=0.05,
        help="Multiplies bandwidth required by every default traffic flow.",
    )
    if abs(new_scale - float(st.session_state.traffic_scale)) > 1e-6:
        st.session_state.traffic_scale = new_scale
        st.session_state.base_requests = load_default_traffic(
            st.session_state.config,
            scale=new_scale,
            include_emergency_surge=st.session_state.include_surge,
        )
        _recompute_simulation()

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        if st.button("▶ Run", use_container_width=True, help="Recalculate routing & recovery"):
            _recompute_simulation()
            st.toast("Simulation recalculated.", icon="✅")
    with col_sb2:
        if st.button("↺ Reset", use_container_width=True, help="Restore healthy network"):
            _reset_all()
            st.toast("Network restored to healthy baseline.", icon="🔄")

    st.divider()
    st.caption("Local deterministic Python engine • NetworkX + Plotly • No paid APIs")


# ---------------------------------------------------------------------------
# Shared live references
# ---------------------------------------------------------------------------
comp = st.session_state.comparison
proposed_res = comp["proposed"]
baseline_res = comp["baseline"]
prop_m = comp["proposed_metrics"]
base_m = comp["baseline_metrics"]
net_stats = get_network_stats(proposed_res["graph"])


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW DASHBOARD
# ---------------------------------------------------------------------------
if selected_page == "📊 Overview Dashboard":
    render_banner(
        "NetRescue AI Command Center",
        "Real-time outage detection, capacity-aware recovery, priority protection, and baseline benchmarking.",
        badge_text=f"Scenario: {st.session_state.active_scenario_name}",
    )

    # Quick demo scenario strip
    sc_cols = st.columns(len(st.session_state.config["scenarios"]) + 2)
    for idx, sc in enumerate(st.session_state.config["scenarios"]):
        short_name = sc["name"].split(":")[0]
        with sc_cols[idx]:
            if st.button(f"⚡ {short_name}", key=f"ov_sc_{idx}", use_container_width=True, help=sc["description"]):
                _apply_preset_scenario(sc)
                st.rerun()
    with sc_cols[-2]:
        if st.button("💾 Save Run", key="ov_save", use_container_width=True):
            msg = _save_current_run()
            st.toast(msg, icon="💾")
    with sc_cols[-1]:
        if st.button("↺ Reset All", key="ov_reset", use_container_width=True):
            _reset_all()
            st.rerun()

    st.markdown("")
    # 8 core metric cards (2 rows of 4)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Routers", net_stats["total_routers"], "MetroNet backbone nodes", "blue")
    with c2:
        render_kpi_card(
            "Active Routers",
            net_stats["active_routers"],
            f"{net_stats['failed_routers']} offline",
            "green" if net_stats["failed_routers"] == 0 else "red",
        )
    with c3:
        render_kpi_card(
            "Active Links",
            net_stats["active_links"],
            f"of {net_stats['total_links']} total links",
            "green",
        )
    with c4:
        render_kpi_card(
            "Failed Links",
            net_stats["failed_links"],
            f"{net_stats['congested_links']} congested",
            "green" if net_stats["failed_links"] == 0 else "red",
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card(
            "Network Availability",
            f"{prop_m['network_availability_pct']:.1f}%",
            "Reachable router pairs",
            "cyan" if prop_m["network_availability_pct"] >= 95 else "orange",
        )
    with c6:
        render_kpi_card(
            "Successful Traffic",
            f"{prop_m['traffic_delivery_pct']:.1f}%",
            f"{prop_m['delivered_requests']}/{prop_m['total_requests']} flows delivered",
            "green" if prop_m["traffic_delivery_pct"] >= 85 else "orange",
        )
    with c7:
        render_kpi_card(
            "Average Latency",
            f"{prop_m['avg_latency_ms']:.1f} ms",
            f"Baseline: {base_m['avg_latency_ms']:.1f} ms",
            "blue",
        )
    with c8:
        render_kpi_card(
            "Failed Services",
            prop_m["failed_requests"],
            f"Critical survival: {prop_m['priority_stats']['Critical']['delivery_pct']:.0f}%",
            "green" if prop_m["failed_requests"] == 0 else "red",
        )

    # Interactive topology + link utilization
    map_col, util_col = st.columns([1.45, 1.0])
    with map_col:
        st.plotly_chart(
            build_network_figure(
                proposed_res["graph"],
                title="Live Topology — NetRescue AI Active Recovery View",
                active_edges=proposed_res["active_route_edges"],
                height=440,
            ),
            use_container_width=True,
        )
    with util_col:
        st.plotly_chart(
            build_link_utilization_chart(
                proposed_res["graph"],
                title="Top Link Utilization (NetRescue AI)",
                use_offered_load=False,
                congestion_threshold=st.session_state.weights["congestion_threshold"] * 100.0,
            ),
            use_container_width=True,
        )

    # Traffic distribution + Baseline vs Proposed comparison
    dist_col, cmp_col = st.columns(2)
    with dist_col:
        st.plotly_chart(
            build_traffic_distribution_chart(
                proposed_res["requests"],
                title="NetRescue Delivery Status by Priority",
            ),
            use_container_width=True,
        )
    with cmp_col:
        st.plotly_chart(
            build_comparison_bar_chart(base_m, prop_m),
            use_container_width=True,
        )

    # Quick recent event log
    with st.expander("Recent Failure & Recovery Events", expanded=False):
        if st.session_state.failure_state.events:
            st.dataframe(
                pd.DataFrame(st.session_state.failure_state.events),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No failures currently active. Trigger a scenario above or visit Failure Simulation.")


# ---------------------------------------------------------------------------
# PAGE 2: NETWORK TOPOLOGY
# ---------------------------------------------------------------------------
elif selected_page == "🗺️ Network Topology":
    render_banner(
        "Network Topology Simulator",
        "Inspect the 14-router MetroNet backbone, link capacities, latencies, and operational statuses.",
    )

    t_top1, t_top2 = st.columns([3, 1])
    with t_top1:
        show_labels = st.checkbox("Show link utilization / capacity labels on map", value=True)
    with t_top2:
        if st.button("↺ Reset Network Topology", use_container_width=True):
            _reset_all()
            st.rerun()

    st.plotly_chart(
        build_network_figure(
            proposed_res["graph"],
            title="MetroNet Backbone Topology (Interactive Hover)",
            active_edges=proposed_res["active_route_edges"],
            height=520,
            show_edge_labels=show_labels,
        ),
        use_container_width=True,
    )

    # Router & Link inspectors
    insp_l, insp_r = st.columns(2)
    g_cur = proposed_res["graph"]
    with insp_l:
        st.subheader("Inspect Router")
        router_ids = sorted(g_cur.nodes(), key=lambda x: int(x[1:]) if x[1:].isdigit() else x)
        sel_router = st.selectbox("Select Router", router_ids)
        rd = g_cur.nodes[sel_router]
        st.markdown(
            f"**{sel_router} — {rd['name']}**  \n"
            f"Type: `{rd['type']}` • Region: `{rd['region']}` • Status: **`{rd['status'].upper()}`**"
        )
        nbr_rows = []
        for nbr in sorted(g_cur.neighbors(sel_router)):
            ed = g_cur[sel_router][nbr]
            nbr_rows.append(
                {
                    "Neighbor": nbr,
                    "Capacity (Mbps)": round(ed["capacity"], 1),
                    "Latency (ms)": round(ed["latency"], 1),
                    "Used BW (Mbps)": round(ed["used_bw"], 1),
                    "Util (%)": round(ed["utilization"] * 100, 1),
                    "Status": ed["status"].title(),
                }
            )
        st.dataframe(pd.DataFrame(nbr_rows), use_container_width=True, hide_index=True)

    with insp_r:
        st.subheader("Inspect Link")
        links = _link_options(g_cur)
        sel_link = st.selectbox("Select Link", links)
        u, v = _parse_link(sel_link)
        ed = g_cur[u][v]
        m1, m2, m3 = st.columns(3)
        m1.metric("Capacity", f"{ed['capacity']:.0f} Mbps")
        m2.metric("Latency", f"{ed['latency']:.1f} ms")
        m3.metric("Utilization", f"{ed['utilization'] * 100:.1f}%")
        st.markdown(
            f"Status: **`{ed['status'].upper()}`** • Original Capacity: `{ed['original_capacity']:.0f} Mbps` • "
            f"Allocated: `{ed['used_bw']:.1f} Mbps` • Free: `{max(ed['capacity'] - ed['used_bw'], 0):.1f} Mbps`"
        )

    st.divider()
    tab_r, tab_l = st.tabs(["Routers Table", "Links Table"])
    with tab_r:
        st.dataframe(get_router_summary_df(g_cur), use_container_width=True, hide_index=True)
    with tab_l:
        st.dataframe(get_link_summary_df(g_cur), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 3: FAILURE SIMULATION
# ---------------------------------------------------------------------------
elif selected_page == "⚡ Failure Simulation":
    render_banner(
        "Failure Detection & Simulation",
        "Inject link outages, router failures, bandwidth reductions, congestion surges, or simultaneous multi-failures.",
    )

    st.subheader("Ready-to-Run Demonstration Scenarios")
    sc_grid = st.columns(2)
    for idx, sc in enumerate(st.session_state.config["scenarios"]):
        with sc_grid[idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{sc['name']}**")
                st.caption(sc["description"])
                if st.button("Load & Run Scenario", key=f"fs_sc_{idx}", use_container_width=True):
                    _apply_preset_scenario(sc)
                    st.rerun()

    st.divider()
    st.subheader("Manual Failure Injection (Combine Multiple Failures)")
    f_col1, f_col2, f_col3 = st.columns(3)
    g_healthy = st.session_state.healthy_graph
    all_links = _link_options(g_healthy)
    all_routers = sorted(g_healthy.nodes(), key=lambda x: int(x[1:]) if x[1:].isdigit() else x)

    with f_col1:
        with st.container(border=True):
            st.markdown("#### A. Link Failure")
            target_link = st.selectbox("Choose link to disable", all_links, key="fl_link")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Disable Link", type="primary", use_container_width=True):
                    u, v = _parse_link(target_link)
                    dis_g = _get_disrupted_graph()
                    fail_link(dis_g, st.session_state.failure_state, u, v)
                    st.session_state.active_scenario_name = "Custom Failure"
                    st.session_state.cascade_result = None
                    _recompute_simulation()
                    st.rerun()
            with b2:
                if st.button("Restore Link", use_container_width=True):
                    u, v = _parse_link(target_link)
                    dis_g = _get_disrupted_graph()
                    restore_link(dis_g, st.session_state.failure_state, u, v)
                    _recompute_simulation()
                    st.rerun()

    with f_col2:
        with st.container(border=True):
            st.markdown("#### B. Router Failure")
            target_router = st.selectbox(
                "Choose router to disable",
                all_routers,
                format_func=lambda r: f"{r} ({g_healthy.nodes[r]['name']})",
                key="fl_router",
            )
            if st.button("Disable Router", type="primary", use_container_width=True):
                dis_g = _get_disrupted_graph()
                fail_router(dis_g, st.session_state.failure_state, target_router)
                st.session_state.active_scenario_name = "Custom Failure"
                st.session_state.cascade_result = None
                _recompute_simulation()
                st.rerun()

    with f_col3:
        with st.container(border=True):
            st.markdown("#### C. Bandwidth Reduction")
            deg_link = st.selectbox("Choose link to throttle", all_links, key="fl_deg_link")
            pct = st.slider("Remaining capacity (%)", 10, 100, 45, step=5)
            if st.button("Apply Reduction", type="primary", use_container_width=True):
                u, v = _parse_link(deg_link)
                dis_g = _get_disrupted_graph()
                reduce_link_bandwidth(dis_g, st.session_state.failure_state, u, v, pct / 100.0)
                st.session_state.active_scenario_name = "Custom Failure"
                st.session_state.cascade_result = None
                _recompute_simulation()
                st.rerun()

    clear_col1, clear_col2 = st.columns([3, 1])
    with clear_col1:
        st.caption(
            f"Active disruptions — Failed Links: **{len(st.session_state.failure_state.failed_links)}** | "
            f"Failed Routers: **{len(st.session_state.failure_state.failed_routers)}** | "
            f"Reduced Links: **{len(st.session_state.failure_state.bandwidth_reductions)}**"
        )
    with clear_col2:
        if st.button("Clear All Failures", use_container_width=True):
            st.session_state.failure_state = restore_failure_state()
            st.session_state.active_scenario_name = "Healthy Baseline"
            st.session_state.cascade_result = None
            _recompute_simulation()
            st.rerun()

    st.plotly_chart(
        build_network_figure(
            proposed_res["graph"],
            title="Live Disruption Impact Map",
            active_edges=proposed_res["active_route_edges"],
            height=430,
        ),
        use_container_width=True,
    )

    aff_col, log_col = st.columns(2)
    with aff_col:
        st.subheader("Affected Services Detected")
        affected = detect_affected_services(
            _get_current_requests(),
            st.session_state.failure_state,
            comp["reference_routes"],
        )
        if affected:
            st.dataframe(pd.DataFrame(affected), use_container_width=True, hide_index=True)
        else:
            st.success("No services are currently impacted by active failures.")

    with log_col:
        st.subheader("Failure Event Log")
        if st.session_state.failure_state.events:
            st.dataframe(
                pd.DataFrame(st.session_state.failure_state.events),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Event log is empty. Inject a failure or load a scenario to begin.")


# ---------------------------------------------------------------------------
# PAGE 4: INTELLIGENT RECOVERY
# ---------------------------------------------------------------------------
elif selected_page == "🧠 Intelligent Recovery":
    render_banner(
        "Intelligent Recovery & Cascading Engine",
        "Capacity-aware, priority-ordered routing with explainable path decisions and bounded cascading overload simulation.",
    )

    with st.expander("Algorithm Route-Scoring Weights", expanded=False):
        st.markdown(
            "Formula: `score(P) = w_lat × (latency(P) / 20) + w_cong × congestion_penalty(P) + w_hop × hops(P)`"
        )
        wc1, wc2, wc3, wc4 = st.columns(4)
        w_lat = wc1.slider("Latency Weight (w_lat)", 0.2, 4.0, float(st.session_state.weights["w_lat"]), 0.1)
        w_cong = wc2.slider("Congestion Weight (w_cong)", 0.5, 6.0, float(st.session_state.weights["w_cong"]), 0.1)
        w_hop = wc3.slider("Hop Weight (w_hop)", 0.0, 2.0, float(st.session_state.weights["w_hop"]), 0.05)
        c_thr = wc4.slider("Congestion Threshold (%)", 60, 95, int(st.session_state.weights["congestion_threshold"] * 100), 5)
        if st.button("Apply Weights & Re-run Recovery", type="primary"):
            st.session_state.weights = {
                "w_lat": w_lat,
                "w_cong": w_cong,
                "w_hop": w_hop,
                "congestion_threshold": c_thr / 100.0,
            }
            _recompute_simulation()
            st.rerun()

    # Explainable route inspector
    st.subheader("Explainable Routing Decision Inspector")
    req_list = proposed_res["requests"]
    sel_id = st.selectbox(
        "Select a traffic flow to inspect NetRescue AI's decision:",
        [r.id for r in req_list],
        format_func=lambda rid: next(
            f"{r.id} | {r.priority} | {r.name} [{r.status.upper()}]"
            for r in req_list
            if r.id == rid
        ),
    )
    sel_req = next(r for r in req_list if r.id == sel_id)

    ex_map, ex_info = st.columns([1.35, 1.0])
    with ex_map:
        st.plotly_chart(
            build_network_figure(
                proposed_res["graph"],
                title=f"Selected Flow Route: {sel_req.id} ({sel_req.source} → {sel_req.destination})",
                active_edges=proposed_res["active_route_edges"],
                highlight_route=sel_req.assigned_route if sel_req.status != "failed" else None,
                height=420,
            ),
            use_container_width=True,
        )
    with ex_info:
        st.markdown(f"### {sel_req.id}: {sel_req.name}")
        status_cls = "ok" if sel_req.status == "delivered" else "info" if sel_req.status == "rerouted" else "fail"
        st.markdown(
            f'<span class="nr-badge {status_cls}">{sel_req.status.upper()}</span>'
            f'<span class="nr-badge warn">{sel_req.priority}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- **Bandwidth Required:** `{sel_req.bandwidth:.1f} Mbps`  \n"
            f"- **Max Latency SLA:** `{sel_req.max_latency:.1f} ms`  \n"
            f"- **Original Route:** `{sel_req.route_str(sel_req.original_route)}`  \n"
            f"- **Selected Route:** `{sel_req.route_str(sel_req.assigned_route)}`  \n"
            f"- **Route Latency:** `{f'{sel_req.actual_latency:.1f} ms' if sel_req.actual_latency is not None else 'N/A'}`  \n"
            f"- **Min Available BW (before/at check):** `{f'{sel_req.min_available_bw:.1f} Mbps' if sel_req.min_available_bw is not None else 'N/A'}`  \n"
            f"- **Route Score:** `{sel_req.route_score if sel_req.route_score is not None else 'N/A'}`  \n"
            f"- **Decision:** {sel_req.recovery_decision}"
        )
        if sel_req.failure_reason:
            st.error(sel_req.failure_reason)

        st.markdown("**Rejected / Alternative Candidate Paths:**")
        if sel_req.rejected_paths:
            st.dataframe(pd.DataFrame(sel_req.rejected_paths), use_container_width=True, hide_index=True)
        else:
            st.caption("Primary path was selected with no rejected alternatives.")

    st.subheader("All Recovery Decisions")
    st.dataframe(traffic_to_dataframe(req_list), use_container_width=True, hide_index=True)

    st.divider()
    # Cascading failure simulation
    st.subheader("Cascading Failure & Iterative Rerouting Simulator")
    cc1, cc2, cc3, cc4 = st.columns(4)
    ov_thr = cc1.slider("Overload Trigger (%)", 65, 100, 85, 5)
    max_it = cc2.slider("Max Iterations Guard", 2, 8, 5)
    deg_fac = cc3.slider("Secondary Capacity Drop (%)", 40, 90, 70, 5)
    with cc4:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔥 Run Cascading Simulation", type="primary", use_container_width=True):
            st.session_state.cascade_result = run_cascading_simulation(
                healthy_graph=st.session_state.healthy_graph,
                disrupted_graph=_get_disrupted_graph(),
                requests=_get_current_requests(),
                failure_state=st.session_state.failure_state,
                overload_threshold=ov_thr / 100.0,
                max_iterations=max_it,
                secondary_degrade_factor=deg_fac / 100.0,
                w_lat=st.session_state.weights["w_lat"],
                w_cong=st.session_state.weights["w_cong"],
                w_hop=st.session_state.weights["w_hop"],
            )

    if st.session_state.cascade_result is not None:
        casc = st.session_state.cascade_result
        st.info(
            f"**Termination:** {casc['terminated_reason']}  |  "
            f"**Recovery Passes:** {casc['recovery_attempts']}  |  "
            f"**Secondary Degraded Links:** {', '.join(casc['secondary_failures']) or 'None'}"
        )
        cs_l, cs_r = st.columns(2)
        with cs_l:
            st.plotly_chart(
                build_cascading_trend_chart(casc["iteration_snapshots"]),
                use_container_width=True,
            )
        with cs_r:
            st.dataframe(
                pd.DataFrame(casc["iteration_snapshots"]),
                use_container_width=True,
                hide_index=True,
            )
        st.markdown("**Cascading Event Log**")
        st.dataframe(pd.DataFrame(casc["event_log"]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: TRAFFIC MANAGEMENT
# ---------------------------------------------------------------------------
elif selected_page == "🚦 Traffic Management":
    render_banner(
        "Traffic Management & Service Priorities",
        "Manage Critical (hospital/emergency), Medium (banking/business), and Normal internet flows.",
    )

    t_ctrl1, t_ctrl2, t_ctrl3, t_ctrl4 = st.columns(4)
    with t_ctrl1:
        surge = st.toggle(
            "Include Emergency Surge (E01–E03)",
            value=bool(st.session_state.include_surge),
        )
        if surge != bool(st.session_state.include_surge):
            st.session_state.include_surge = surge
            st.session_state.base_requests = load_default_traffic(
                st.session_state.config,
                scale=st.session_state.traffic_scale,
                include_emergency_surge=surge,
            )
            _recompute_simulation()
            st.rerun()
    with t_ctrl2:
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)
    with t_ctrl3:
        if st.button("Generate 14 Seeded Flows", use_container_width=True):
            st.session_state.base_requests = generate_random_traffic(
                st.session_state.healthy_graph,
                count=14,
                scale=st.session_state.traffic_scale,
                seed=int(seed),
            )
            st.session_state.custom_traffic = []
            st.session_state.active_scenario_name = f"Seeded Traffic (seed={int(seed)})"
            _recompute_simulation()
            st.rerun()
    with t_ctrl4:
        if st.button("Restore Default Traffic", use_container_width=True):
            st.session_state.include_surge = False
            st.session_state.custom_traffic = []
            st.session_state.base_requests = load_default_traffic(
                st.session_state.config, scale=st.session_state.traffic_scale
            )
            _recompute_simulation()
            st.rerun()

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(
            build_bandwidth_pie_chart(proposed_res["requests"]),
            use_container_width=True,
        )
    with ch2:
        st.plotly_chart(
            build_traffic_distribution_chart(proposed_res["requests"]),
            use_container_width=True,
        )

    with st.expander("➕ Add Custom Traffic Request", expanded=False):
        nodes = sorted(st.session_state.healthy_graph.nodes())
        with st.form("add_traffic_form", clear_on_submit=True):
            fc1, fc2, fc3 = st.columns(3)
            name = fc1.text_input("Service Name", value="Mobile Trauma Unit")
            src = fc2.selectbox("Source Router", nodes, index=7 if len(nodes) > 7 else 0)
            dst = fc3.selectbox("Destination Router", nodes, index=3 if len(nodes) > 3 else 1)
            fc4, fc5, fc6 = st.columns(3)
            bw = fc4.number_input("Required Bandwidth (Mbps)", min_value=5.0, max_value=200.0, value=30.0, step=5.0)
            prio = fc5.selectbox("Priority Class", ["Critical", "Medium", "Normal"])
            max_lat = fc6.number_input("Max Latency SLA (ms)", min_value=10.0, max_value=150.0, value=40.0, step=5.0)
            submitted = st.form_submit_button("Add Flow & Recalculate", type="primary")
            if submitted:
                if src == dst:
                    st.error("Source and destination routers must be different.")
                else:
                    new_id = f"C{len(st.session_state.custom_traffic) + 1:02d}"
                    st.session_state.custom_traffic.append(
                        TrafficRequest(
                            id=new_id,
                            name=name.strip() or f"Custom Flow {new_id}",
                            source=src,
                            destination=dst,
                            bandwidth=float(bw),
                            priority=prio,
                            max_latency=float(max_lat),
                        )
                    )
                    _recompute_simulation()
                    st.rerun()

    st.subheader("Active Traffic Requests & Delivery Outcomes")
    st.dataframe(traffic_to_dataframe(proposed_res["requests"]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6: PERFORMANCE COMPARISON
# ---------------------------------------------------------------------------
elif selected_page == "📈 Performance Comparison":
    render_banner(
        "Performance Comparison: Baseline vs NetRescue AI",
        "Both algorithms execute on identical topologies, identical disruptions, and identical traffic demands.",
        badge_text="Reproducible Benchmark",
    )

    act1, act2, act3 = st.columns([1.2, 1.2, 2.6])
    with act1:
        if st.button("💾 Save Comparison to History", type="primary", use_container_width=True):
            msg = _save_current_run()
            st.toast(msg, icon="💾")
            st.success(msg)
    with act2:
        csv_data = comp["comparison_df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Export CSV Report",
            data=csv_data,
            file_name="netrescue_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Highlight cards
    k1, k2, k3, k4 = st.columns(4)
    delta_del = prop_m["traffic_delivery_pct"] - base_m["traffic_delivery_pct"]
    delta_crit = (
        prop_m["priority_stats"]["Critical"]["delivery_pct"]
        - base_m["priority_stats"]["Critical"]["delivery_pct"]
    )
    delta_peak = prop_m["peak_link_utilization_pct"] - base_m["peak_link_utilization_pct"]
    k1.metric(
        "Traffic Delivery (%)",
        f"{prop_m['traffic_delivery_pct']:.1f}%",
        f"{delta_del:+.1f}% vs Baseline",
    )
    k2.metric(
        "Critical Survival (%)",
        f"{prop_m['priority_stats']['Critical']['delivery_pct']:.1f}%",
        f"{delta_crit:+.1f}% vs Baseline",
    )
    k3.metric(
        "Peak Link Util (%)",
        f"{prop_m['peak_link_utilization_pct']:.1f}%",
        f"{delta_peak:+.1f}% vs Baseline",
        delta_color="inverse",
    )
    k4.metric(
        "Failed Requests",
        prop_m["failed_requests"],
        f"{prop_m['failed_requests'] - base_m['failed_requests']:+d} vs Baseline",
        delta_color="inverse",
    )

    st.subheader("Side-by-Side Network State")
    m_base, m_prop = st.columns(2)
    with m_base:
        st.plotly_chart(
            build_network_figure(
                baseline_res["graph"],
                title="Baseline Dijkstra (Latency-Only)",
                active_edges=baseline_res["active_route_edges"],
                height=390,
                show_edge_labels=False,
            ),
            use_container_width=True,
        )
    with m_prop:
        st.plotly_chart(
            build_network_figure(
                proposed_res["graph"],
                title="NetRescue AI (Capacity-Aware Priority)",
                active_edges=proposed_res["active_route_edges"],
                height=390,
                show_edge_labels=False,
            ),
            use_container_width=True,
        )

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            build_comparison_bar_chart(base_m, prop_m),
            use_container_width=True,
        )
    with c_right:
        st.plotly_chart(
            build_latency_failed_chart(base_m, prop_m),
            use_container_width=True,
        )

    st.subheader("Full Evaluation Metrics Table")
    st.dataframe(comp["comparison_df"], use_container_width=True, hide_index=True)

    st.subheader("Service Delivery by Priority Class")
    prio_rows = []
    for prio in ("Critical", "Medium", "Normal"):
        b = base_m["priority_stats"][prio]
        p = prop_m["priority_stats"][prio]
        prio_rows.append(
            {
                "Priority": prio,
                "Total Flows": p["total"],
                "Baseline Delivered": b["delivered"],
                "Baseline (%)": b["delivery_pct"],
                "NetRescue Delivered": p["delivered"],
                "NetRescue (%)": p["delivery_pct"],
                "Improvement (%)": round(p["delivery_pct"] - b["delivery_pct"], 1),
            }
        )
    st.dataframe(pd.DataFrame(prio_rows), use_container_width=True, hide_index=True)

    with st.expander("Metric Assumptions & Limitations", expanded=False):
        st.markdown(
            """
            - **Network Availability (%)**: Percentage of all router pairs connected in the usable graph after failed routers and failed links are removed.
            - **Traffic Delivery (%)**: Flows that satisfy both link bandwidth capacity and end-to-end latency SLA limits.
            - **Baseline Link Utilization**: Measured using *offered load* (`offered_load / capacity`), because latency-only Dijkstra blindly pushes traffic onto shortest paths even past 100% capacity.
            - **NetRescue Link Utilization**: Measured using *admitted allocated bandwidth* (`used_bw / capacity`), which stays capped at ≤ 100% because infeasible paths are rejected.
            - **Average Latency (ms)**: Computed across successfully delivered/rerouted flows only; NetRescue may show slightly higher average latency than Baseline when detouring traffic around overloaded core links to prevent packet drops.
            - **Recovery Time (ms)**: Local Python execution wall-time on a 14-router graph; real-world hardware control-plane convergence would additionally incur protocol propagation delays.
            """
        )


# ---------------------------------------------------------------------------
# PAGE 7: SIMULATION HISTORY
# ---------------------------------------------------------------------------
elif selected_page == "🗂️ Simulation History":
    render_banner(
        "Simulation History (SQLite)",
        "Review and trend previous benchmark runs saved locally in SQLite.",
    )

    h_df = load_history_df()
    if h_df.empty and st.session_state.session_history:
        h_df = pd.DataFrame(st.session_state.session_history)

    hc1, hc2, hc3 = st.columns([1.2, 1.2, 2.6])
    with hc1:
        if st.button("💾 Save Current Run", type="primary", use_container_width=True):
            st.toast(_save_current_run(), icon="💾")
            st.rerun()
    with hc2:
        if st.button("🗑 Clear History", use_container_width=True):
            clear_history()
            st.session_state.session_history = []
            st.rerun()

    if h_df.empty:
        st.info(
            "No simulation runs saved yet. Load a scenario or click **Save Current Run** above to start tracking performance history."
        )
    else:
        st.plotly_chart(build_history_trend_chart(h_df), use_container_width=True)
        st.dataframe(h_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 8: ABOUT PROJECT
# ---------------------------------------------------------------------------
elif selected_page == "ℹ️ About Project":
    render_banner(
        "About NetRescue AI",
        "Problem Statement 8: Autonomous Internet Outage Survival and Network Intelligence Simulator.",
        badge_text="Hackathon Prototype",
    )

    a1, a2 = st.columns(2)
    with a1:
        st.subheader("Project Overview")
        st.markdown(
            """
            **NetRescue AI** is a completely local, software-based network resilience simulator
            built in Python with NetworkX, Plotly, and Streamlit. It demonstrates how a
            communication network can detect unexpected outages, identify affected services,
            protect mission-critical hospital and emergency traffic, and prevent cascading
            overloads through intelligent rerouting.

            > **Transparency Note:** NetRescue AI is an **intelligent algorithm-based
            > simulator** using deterministic graph and heuristic optimization algorithms.
            > It is **not** a trained machine-learning model, and it does **not** control
            > physical internet infrastructure.
            """
        )

        st.subheader("Technology Stack")
        st.markdown(
            """
            - **Backend & UI:** Python 3.12, Streamlit
            - **Graph & Algorithms:** NetworkX, Dijkstra, K-shortest simple paths, capacity-aware greedy recovery
            - **Visualization:** Plotly interactive graphs & charts
            - **Data & Storage:** NumPy, Pandas, JSON topology config, SQLite history
            - **Testing:** Pytest
            """
        )

    with a2:
        st.subheader("Proposed Route-Scoring Algorithm")
        st.markdown(
            """
            Unlike conventional latency-only Dijkstra routing, NetRescue AI:
            1. Filters out failed routers and failed links.
            2. Sorts flows by priority (`Critical → Medium → Normal`), then SLA tightness.
            3. Evaluates up to *K = 12* alternative simple paths per request.
            4. Rejects paths violating bandwidth capacity or latency SLA limits.
            5. Scores feasible candidates using:
            """
        )
        st.code(
            "score(P) = w_lat * (latency(P) / 20.0)\n"
            "         + w_cong * sum(((used + bw) / cap)^2 + threshold_penalty)\n"
            "         + w_hop * hop_count(P)",
            language="text",
        )
        st.markdown(
            """
            6. Allocates bandwidth and updates remaining link capacities.
            7. Performs bounded congestion-relief rerouting to prevent loops and hot spots.
            8. Explains every accepted and rejected route decision transparently.
            """
        )

        st.subheader("Known Limitations")
        st.markdown(
            """
            - Static topology snapshot loaded from JSON (no live SNMP/BGP ingestion).
            - Unidirectional flow allocation without TCP slow-start or packet-level queueing simulation.
            - Greedy priority ordering is fast and explainable, though not guaranteed globally optimal like an ILP solver.
            """
        )
