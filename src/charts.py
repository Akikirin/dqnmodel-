"""Interactive Plotly charts for Streamlit dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .results_loader import kfold_is_rate_metric, kfold_metric_label


def _no_data(title: str = "No data") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=title, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    fig.update_layout(height=320)
    return fig


def fig_training_history(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        return _no_data("No training history")
    d = df.copy()
    d["episode"] = range(1, len(d) + 1)
    d["reward_smooth"] = d["episode_reward"].rolling(10, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["episode"], y=d["episode_reward"], name="Episode reward", opacity=0.35, mode="lines"))
    fig.add_trace(go.Scatter(x=d["episode"], y=d["reward_smooth"], name="Smoothed (10-ep)", line=dict(width=3)))
    if "loss" in d.columns:
        fig.add_trace(
            go.Scatter(x=d["episode"], y=d["loss"], name="Loss", yaxis="y2", line=dict(dash="dot"))
        )
        fig.update_layout(
            yaxis2=dict(title="Loss", overlaying="y", side="right"),
        )
    fig.update_layout(
        title="DQN Training Progress",
        xaxis_title="Episode",
        yaxis_title="Total reward",
        hovermode="x unified",
        height=420,
    )
    return fig


def fig_train_test_comparison(summary: dict) -> go.Figure:
    if not summary:
        return _no_data("No validation summary")
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Train", "Test"],
                y=[summary.get("train_reward_mean", 0), summary.get("test_reward_mean", 0)],
                text=[f"{summary.get('train_reward_mean', 0):.3f}", f"{summary.get('test_reward_mean', 0):.3f}"],
                textposition="outside",
                marker_color=["#2ecc71", "#3498db"],
            )
        ]
    )
    fig.update_layout(title="Train vs Test Validation Reward", yaxis_title="Mean episode reward", height=380)
    return fig


def fig_train_test_reward_by_episode(
    hist_df: pd.DataFrame | None,
    summary: dict | None = None,
) -> go.Figure:
    if hist_df is None or hist_df.empty:
        return _no_data("No training history")

    d = hist_df.copy()
    if "episode" not in d.columns:
        d["episode"] = range(1, len(d) + 1)

    fig = go.Figure()
    has_eval = (
        "test_eval_reward" in d.columns
        and pd.to_numeric(d["test_eval_reward"], errors="coerce").notna().any()
    )

    if "episode_reward" in d.columns:
        smooth = pd.to_numeric(d["episode_reward"], errors="coerce").rolling(10, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=d["episode"],
                y=smooth,
                name="Training rollout (smoothed)",
                mode="lines",
                line=dict(color="#95a5a6", width=1, dash="dot"),
                opacity=0.65,
            )
        )

    if has_eval:
        eval_d = d[pd.to_numeric(d["test_eval_reward"], errors="coerce").notna()].copy()
        if (
            "train_eval_reward" in eval_d.columns
            and pd.to_numeric(eval_d["train_eval_reward"], errors="coerce").notna().any()
        ):
            fig.add_trace(
                go.Scatter(
                    x=eval_d["episode"],
                    y=pd.to_numeric(eval_d["train_eval_reward"], errors="coerce"),
                    name="Train (greedy eval)",
                    mode="lines+markers",
                    line=dict(color="#2ecc71", width=2.5),
                    marker=dict(size=6),
                )
            )
        fig.add_trace(
            go.Scatter(
                x=eval_d["episode"],
                y=pd.to_numeric(eval_d["test_eval_reward"], errors="coerce"),
                name="Test (greedy eval)",
                mode="lines+markers",
                line=dict(color="#3498db", width=2.5),
                marker=dict(size=6),
            )
        )
    elif summary:
        test_mean = summary.get("test_reward_mean")
        train_mean = summary.get("train_reward_mean")
        if test_mean is not None:
            fig.add_hline(
                y=float(test_mean),
                line_dash="dash",
                line_color="#3498db",
                annotation_text="Final test (post-training)",
            )
        if train_mean is not None:
            fig.add_hline(
                y=float(train_mean),
                line_dash="dash",
                line_color="#2ecc71",
                annotation_text="Final train (post-training)",
            )

    fig.update_layout(
        title="Train vs Test reward by episode",
        xaxis_title="Episode",
        yaxis_title="Mean episode reward",
        hovermode="x unified",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


_KFOLD_TEST_METRIC_COLORS = {
    "test_reward_mean": "#9b59b6",
    "test_topsis_top5_hit_rate": "#e74c3c",
    "test_slate_hybrid_hit_rate": "#3498db",
    "test_topsis_alignment": "#e67e22",
}

_KFOLD_DEFAULT_TEST_METRICS = [
    "test_reward_mean",
    "test_topsis_top5_hit_rate",
    "test_slate_hybrid_hit_rate",
]


def fig_kfold_cv(cv_df: pd.DataFrame) -> go.Figure:
    """Legacy wrapper — prefer fig_kfold_cv_by_mode."""
    if cv_df is None or cv_df.empty:
        return _no_data("No K-fold results")
    return fig_kfold_cv_by_mode(
        cv_df,
        selected_mode=None,
        selected_metric="test_reward_mean",
        show_all_test_metrics=True,
        mode_label="Selected mode",
    )


def fig_kfold_cv_by_mode(
    mode_df: pd.DataFrame | None,
    selected_mode: str | None,
    selected_metric: str = "test_reward_mean",
    show_all_test_metrics: bool = True,
    mode_label: str | None = None,
) -> go.Figure:
    if mode_df is None or mode_df.empty:
        return _no_data("No K-fold results for this model")

    d = mode_df.copy()
    if "fold" in d.columns:
        d = d[~d["fold"].astype(str).str.upper().eq("MEAN")]
        d = d.sort_values("fold")

    label = mode_label or selected_mode or "Model"
    metrics = (
        [m for m in _KFOLD_DEFAULT_TEST_METRICS if m in d.columns]
        if show_all_test_metrics
        else [selected_metric]
    )
    metrics = [m for m in metrics if m in d.columns]
    if not metrics:
        return _no_data("No test metrics available")

    fig = go.Figure()
    for metric in metrics:
        vals = pd.to_numeric(d[metric], errors="coerce")
        fig.add_trace(
            go.Scatter(
                x=d["fold"].astype(str),
                y=vals,
                name=kfold_metric_label(metric),
                mode="lines+markers",
                line=dict(width=2.5, color=_KFOLD_TEST_METRIC_COLORS.get(metric, "#34495e")),
                marker=dict(size=7),
            )
        )

    fig.update_layout(
        title=f"K-Fold test results — {label}",
        xaxis_title="Fold",
        yaxis_title="Value",
        height=420,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if len(metrics) == 1 and kfold_is_rate_metric(metrics[0]):
        fig.update_yaxes(tickformat=".0%")
    elif show_all_test_metrics:
        fig.update_yaxes(title="Reward / rate (see legend)")
    return fig


def fig_kfold_all_models_one_metric(
    fold_mode_df: pd.DataFrame | None,
    metric: str = "test_reward_mean",
) -> go.Figure:
    if fold_mode_df is None or fold_mode_df.empty or metric not in fold_mode_df.columns:
        return _no_data("No per-fold mode data")

    d = fold_mode_df.copy()
    fig = go.Figure()
    mode_col = "mode_label" if "mode_label" in d.columns else "mode"
    for mode_key, grp in d.groupby("mode"):
        grp = grp.sort_values("fold")
        name = grp[mode_col].iloc[0] if mode_col in grp.columns else str(mode_key)
        color = "#e74c3c" if mode_key == "full_fusion" else None
        fig.add_trace(
            go.Scatter(
                x=grp["fold"].astype(str),
                y=pd.to_numeric(grp[metric], errors="coerce"),
                name=name,
                mode="lines+markers",
                line=dict(width=2.5, color=color),
                marker=dict(size=6),
            )
        )

    fig.update_layout(
        title=f"K-Fold per fold: {kfold_metric_label(metric)} (all models)",
        xaxis_title="Fold",
        yaxis_title=kfold_metric_label(metric),
        height=420,
        hovermode="x unified",
    )
    if kfold_is_rate_metric(metric):
        fig.update_yaxes(tickformat=".0%")
    return fig


def fig_kfold_mode_comparison(
    agg_df: pd.DataFrame,
    metric: str = "test_reward_mean",
) -> go.Figure:
    if agg_df is None or agg_df.empty:
        return _no_data("No K-fold mode comparison")
    ycol = f"{metric}_mean"
    err_col = f"{metric}_std"
    if ycol not in agg_df.columns:
        return _no_data(f"Missing aggregated column: {ycol}")

    d = agg_df.copy()
    if ycol in d.columns:
        d = d.sort_values(ycol, ascending=False)
    x = d["mode_label"] if "mode_label" in d.columns else d["mode"]
    colors = ["#e74c3c" if m == "full_fusion" else "#3498db" for m in d["mode"]]
    vals = pd.to_numeric(d[ycol], errors="coerce")

    if kfold_is_rate_metric(metric):
        text = [f"{v:.1%}" for v in vals]
        tickformat = ".0%"
        y_title = f"Mean {kfold_metric_label(metric)} (± std across folds)"
    else:
        text = [f"{v:.3f}" for v in vals]
        tickformat = None
        y_title = f"Mean {kfold_metric_label(metric)} (± std across folds)"

    fig = go.Figure(
        go.Bar(
            x=x,
            y=vals,
            error_y=dict(type="data", array=pd.to_numeric(d[err_col], errors="coerce").fillna(0)),
            marker_color=colors,
            text=text,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"K-Fold average: {kfold_metric_label(metric)} by integration mode",
        yaxis_title=y_title,
        yaxis_tickformat=tickformat,
        height=420,
    )
    return fig


def _add_mean_std_band(
    fig: go.Figure,
    x: pd.Series,
    mean: pd.Series,
    std: pd.Series,
    name: str,
    color: str,
    fill: str,
) -> None:
    upper = mean + std.fillna(0)
    lower = mean - std.fillna(0)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=upper,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=lower,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=fill,
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=mean,
            name=name,
            mode="lines+markers",
            line=dict(width=2.5, color=color),
            marker=dict(size=5),
        )
    )


def fig_kfold_avg_training_progress(
    agg_df: pd.DataFrame | None,
    mode_label: str = "Model",
) -> go.Figure:
    if agg_df is None or agg_df.empty:
        return _no_data("No averaged training history")

    d = agg_df.sort_values("episode")
    fig = go.Figure()
    has_eval = (
        "test_eval_mean" in d.columns
        and pd.to_numeric(d["test_eval_mean"], errors="coerce").notna().any()
    )

    if "episode_reward_mean" in d.columns:
        smooth = pd.to_numeric(d["episode_reward_mean"], errors="coerce").rolling(
            10, min_periods=1
        ).mean()
        fig.add_trace(
            go.Scatter(
                x=d["episode"],
                y=smooth,
                name="Training rollout (mean, smoothed)",
                mode="lines",
                line=dict(color="#95a5a6", width=1, dash="dot"),
                opacity=0.7,
            )
        )

    if has_eval:
        train_mean = pd.to_numeric(d["train_eval_mean"], errors="coerce")
        train_std = pd.to_numeric(d.get("train_eval_std", 0), errors="coerce").fillna(0)
        eval_mask = train_mean.notna()
        if eval_mask.any():
            _add_mean_std_band(
                fig,
                d.loc[eval_mask, "episode"],
                train_mean.loc[eval_mask],
                train_std.loc[eval_mask],
                "Train eval (mean ± std)",
                "#2ecc71",
                "rgba(46, 204, 113, 0.15)",
            )

        test_mean = pd.to_numeric(d["test_eval_mean"], errors="coerce")
        test_std = pd.to_numeric(d.get("test_eval_std", 0), errors="coerce").fillna(0)
        eval_mask = test_mean.notna()
        if eval_mask.any():
            _add_mean_std_band(
                fig,
                d.loc[eval_mask, "episode"],
                test_mean.loc[eval_mask],
                test_std.loc[eval_mask],
                "Test eval (mean ± std)",
                "#3498db",
                "rgba(52, 152, 219, 0.15)",
            )
    elif "episode_reward_mean" in d.columns:
        fig.add_annotation(
            text="Periodic train/test eval not logged — showing mean rollout reward only",
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.12,
            showarrow=False,
            font=dict(size=11),
        )

    fig.update_layout(
        title=f"K-Fold average DQN training progress — {mode_label}",
        xaxis_title="Episode",
        yaxis_title="Reward",
        height=440,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(b=80),
    )
    return fig


def fig_kfold_hybrid_reward_bars_avg(
    fold_mode_df: pd.DataFrame | None,
    highlight_mode: str = "full_fusion",
) -> go.Figure:
    if fold_mode_df is None or fold_mode_df.empty or "test_reward_mean" not in fold_mode_df.columns:
        return _no_data("No per-fold hybrid reward data")

    d = fold_mode_df.copy()
    mode_col = "mode_label" if "mode_label" in d.columns else "mode"
    modes_order = d.groupby("mode")[mode_col].first().sort_index()
    mode_keys = list(modes_order.index)

    fig = go.Figure()
    fold_colors = ["#1abc9c", "#3498db", "#9b59b6", "#e67e22", "#34495e"]

    for i, fold_num in enumerate(sorted(d["fold"].unique())):
        fold_data = d[d["fold"] == fold_num]
        x_labels = []
        y_vals = []
        for mode_key in mode_keys:
            row = fold_data[fold_data["mode"] == mode_key]
            if row.empty:
                continue
            x_labels.append(modes_order[mode_key])
            y_vals.append(float(row["test_reward_mean"].iloc[0]))
        if not x_labels:
            continue
        fig.add_trace(
            go.Bar(
                name=f"Fold {int(fold_num)}",
                x=x_labels,
                y=y_vals,
                marker_color=fold_colors[i % len(fold_colors)],
            )
        )

    avg_points: list[float] = []
    avg_x: list[str] = []
    for mode_key in mode_keys:
        sub = d[d["mode"] == mode_key]
        if sub.empty:
            continue
        avg_x.append(modes_order[mode_key])
        avg_points.append(float(pd.to_numeric(sub["test_reward_mean"], errors="coerce").mean()))

    fig.add_trace(
        go.Scatter(
            x=avg_x,
            y=avg_points,
            name="Fold average",
            mode="lines+markers",
            line=dict(width=3, color="#e74c3c", dash="solid"),
            marker=dict(size=10, symbol="diamond"),
            yaxis="y",
        )
    )

    fig.update_layout(
        barmode="group",
        title="K-Fold test reward (hybrid) — bars by fold, line = fold average",
        xaxis_title="Integration mode",
        yaxis_title="Mean episode reward (hybrid)",
        height=440,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def fig_kfold_train_test_bars(cv_df: pd.DataFrame, mode_label: str | None = None) -> go.Figure:
    if cv_df is None or cv_df.empty:
        return _no_data()
    d = cv_df[~cv_df["fold"].astype(str).str.upper().eq("MEAN")].copy()
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Train", x=d["fold"].astype(str), y=d["train_reward_mean"], marker_color="#2ecc71"))
    fig.add_trace(go.Bar(name="Test", x=d["fold"].astype(str), y=d["test_reward_mean"], marker_color="#e67e22"))
    title = "Train vs Test Reward per Fold"
    if mode_label:
        title = f"{title} — {mode_label}"
    fig.update_layout(barmode="group", title=title, height=400)
    return fig


def fig_topsis_distribution(topsis_df: pd.DataFrame) -> go.Figure:
    if topsis_df is None or topsis_df.empty:
        return _no_data("No TOPSIS results")
    fig = px.histogram(
        topsis_df,
        x="topsis_score",
        nbins=45,
        color_discrete_sequence=["#1abc9c"],
        title="TOPSIS score (rescaled 0–1 per customer)",
    )
    fig.update_layout(height=380)
    return fig


def fig_topsis_by_step(topsis_df: pd.DataFrame, customer_id: int) -> go.Figure:
    sub = topsis_df[topsis_df["customer_id"] == customer_id] if topsis_df is not None else pd.DataFrame()
    if sub.empty:
        return _no_data("Customer not found")
    if "step" in sub.columns and sub["step"].nunique() > 1:
        agg = sub.groupby("step", as_index=False)["topsis_score"].max()
        title = f"Best TOPSIS score per step (customer {customer_id})"
        fig = px.line(agg, x="step", y="topsis_score", markers=True, title=title)
    else:
        best = float(sub["topsis_score"].max())
        fig = px.bar(
            x=["max topsis_score"],
            y=[best],
            title=f"TOPSIS score range (customer {customer_id}, {len(sub)} products)",
        )
    fig.update_layout(height=360)
    return fig


def fig_topsis_top_products(
    topsis_df: pd.DataFrame,
    customer_id: int,
    step: int | None = None,
    top_n: int = 15,
) -> go.Figure:
    sub = topsis_df[topsis_df["customer_id"] == customer_id] if topsis_df is not None else pd.DataFrame()
    if step is not None and "step" in sub.columns:
        sub = sub[sub["step"] == step]
    if sub.empty:
        return _no_data()
    sub = sub.nlargest(top_n, "topsis_score")
    xcol = "product_code" if "product_code" in sub.columns else "product_id"
    step_label = f"step {step}" if step is not None else "all products"
    fig = px.bar(
        sub,
        x=xcol,
        y="topsis_score",
        title=f"Top {top_n} by rescaled topsis_score — rank 1 = best ({step_label}, customer {customer_id})",
        color="topsis_score",
    )
    fig.update_layout(height=400, xaxis_tickangle=-45)
    return fig


def fig_far_confidence(rules_df: pd.DataFrame) -> go.Figure:
    if rules_df is None or rules_df.empty:
        return _no_data("No fuzzy association rules")
    d = rules_df.head(25).copy()
    if "fuzzy_rule" in d.columns:
        label = d["fuzzy_rule"]
    elif "rule" in d.columns:
        label = d["rule"]
    else:
        label = d.get("antecedent", d.index.astype(str))
    fig = px.bar(
        d,
        x="confidence",
        y=label,
        orientation="h",
        color="support",
        color_continuous_scale="Blues",
        title="Fuzzy Association Rules (confidence & support)",
    )
    fig.update_layout(height=max(400, len(d) * 22), yaxis=dict(autorange="reversed"))
    return fig


def fig_far_support_lift(rules_df: pd.DataFrame) -> go.Figure:
    if rules_df is None or rules_df.empty or "lift" not in rules_df.columns:
        return _no_data()
    d = rules_df.head(30)
    fig = px.scatter(
        d,
        x="support",
        y="confidence",
        size="lift",
        hover_data=["fuzzy_rule"] if "fuzzy_rule" in d.columns else (["rule"] if "rule" in d.columns else None),
        title="FAR Rules: Support vs Confidence (size = lift)",
    )
    fig.update_layout(height=420)
    return fig


def fig_adaptive_fuzzy_mf(fuzzy_classes_df: pd.DataFrame, parameter: str) -> go.Figure:
    d = fuzzy_classes_df[fuzzy_classes_df["parameter"] == parameter] if fuzzy_classes_df is not None else pd.DataFrame()
    if d.empty:
        return _no_data()
    x = np.linspace(d["data_min"].iloc[0], d["data_max"].iloc[0], 120)

    def tri(xv, a, b, c):
        return np.maximum(np.minimum((xv - a) / (b - a + 1e-9), (c - xv) / (c - b + 1e-9)), 0)

    fig = go.Figure()
    colors = {"low": "#e74c3c", "medium": "#f39c12", "high": "#27ae60"}
    for _, row in d.iterrows():
        y = tri(x, row["mf_a"], row["mf_b"], row["mf_c"])
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=str(row["fuzzy_class"]),
                mode="lines",
                fill="tozeroy",
                line=dict(color=colors.get(row["fuzzy_class"], "#333")),
            )
        )
    fig.update_layout(
        title=f"Adaptive fuzzy membership: {parameter}",
        xaxis_title="Normalized value",
        yaxis_title="Membership degree",
        height=400,
    )
    return fig


def fig_qvalues_bar(q_df: pd.DataFrame, customer_id: int, step: int, top_n: int = 25) -> go.Figure:
    sub = q_df[(q_df["customer_id"] == customer_id) & (q_df["step"] == step)] if q_df is not None else pd.DataFrame()
    if sub.empty:
        return _no_data()
    sub = sub.sort_values("q_value", ascending=False).head(top_n)
    xcol = "product_code" if "product_code" in sub.columns else "product_id"
    colors = ["#e74c3c" if b else "#3498db" for b in sub.get("is_best_action", [0] * len(sub))]
    fig = go.Figure(go.Bar(x=sub[xcol], y=sub["q_value"], marker_color=colors))
    fig.update_layout(
        title=f"DQN Q-values (customer {customer_id}, step {step}) — red = best action",
        xaxis_tickangle=-45,
        height=420,
    )
    return fig


def fig_dqn_customer_trajectory(dqn_df: pd.DataFrame, customer_code) -> go.Figure:
    sub = dqn_df[dqn_df["customer_code"] == customer_code] if "customer_code" in dqn_df.columns else pd.DataFrame()
    if sub.empty and "customer_id" in dqn_df.columns:
        sub = dqn_df[dqn_df["customer_id"] == customer_code]
    if sub.empty:
        return _no_data()
    sub = sub.sort_values("step")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=("Reward", "Q-values"))
    fig.add_trace(go.Scatter(x=sub["step"], y=sub["reward"], mode="lines+markers", name="Reward"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub["step"], y=sub["best_q_value"], name="Best Q", mode="lines+markers"), row=2, col=1)
    fig.add_trace(go.Scatter(x=sub["step"], y=sub["selected_q_value"], name="Selected Q", mode="lines+markers"), row=2, col=1)
    fig.update_layout(title=f"DQN trajectory — {customer_code}", height=520, hovermode="x unified")
    fig.update_xaxes(title_text="Step", row=2, col=1)
    return fig


def fig_dqn_state_radar(dqn_df: pd.DataFrame, customer_code, step: int) -> go.Figure:
    sub = dqn_df[dqn_df["customer_code"] == customer_code] if "customer_code" in dqn_df.columns else pd.DataFrame()
    if sub.empty:
        return _no_data()
    row = sub[sub["step"] == step]
    if row.empty:
        return _no_data()
    row = row.iloc[0]
    state_cols = [c for c in ["gaze_duration", "interaction_time", "immersion", "avatar_interaction"] if c in row.index]
    if not state_cols:
        return _no_data()
    vals = [float(row[c]) for c in state_cols]
    labels = [c.replace("_", " ").title() for c in state_cols]
    fig = go.Figure(
        data=go.Scatterpolar(r=vals + [vals[0]], theta=labels + [labels[0]], fill="toself", name="State")
    )
    fig.update_layout(title=f"Psychological state @ step {step}", polar=dict(radialaxis=dict(range=[0, 1])), height=400)
    return fig


def fig_dqn_action_comparison(dqn_df: pd.DataFrame) -> go.Figure:
    if dqn_df is None or dqn_df.empty:
        return _no_data()
    match = (dqn_df["best_action"] == dqn_df["dqn_selected_action"]).mean() if "best_action" in dqn_df.columns else 0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=match * 100,
            title={"text": "DQN greedy matches argmax(Q)"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#3498db"}},
            number={"suffix": "%"},
        )
    )
    fig.update_layout(height=320)
    return fig


def fig_criteria_fuzzy_pie(far_detail_or_topsis: pd.DataFrame, criterion: str) -> go.Figure:
    col = f"{criterion}_fuzzy_HML"
    if far_detail_or_topsis is None or col not in far_detail_or_topsis.columns:
        col = f"{criterion}_fuzzy_class"
    if far_detail_or_topsis is None or col not in far_detail_or_topsis.columns:
        return _no_data()
    counts = far_detail_or_topsis[col].value_counts().reset_index()
    counts.columns = ["class", "count"]
    fig = px.pie(counts, names="class", values="count", title=f"Fuzzy class distribution: {criterion}")
    fig.update_layout(height=360)
    return fig


def fig_metrics_cards(summary: dict) -> go.Figure:
    if not summary:
        return _no_data()
    fig = make_subplots(rows=1, cols=4, specs=[[{"type": "indicator"}] * 4])
    items = [
        ("Train reward", summary.get("train_reward_mean", 0), ""),
        ("Test reward", summary.get("test_reward_mean", 0), ""),
        ("TOPSIS align", summary.get("test_topsis_alignment", 0) * 100, "%"),
        ("FAR rules", summary.get("n_fuzzy_rules", 0), ""),
    ]
    for i, (title, val, suffix) in enumerate(items):
        fig.add_trace(
            go.Indicator(mode="number", value=val, title={"text": title}, number={"suffix": suffix}),
            row=1,
            col=i + 1,
        )
    fig.update_layout(height=200, title="Validation overview")
    return fig


def fig_fpis_fnis(fpis_df: pd.DataFrame) -> go.Figure:
    if fpis_df is None or fpis_df.empty:
        return _no_data("No FPIS/FNIS data")
    d = fpis_df.copy()
    if "criterion_display" in d.columns:
        d["criterion_short"] = d["criterion_display"]
    elif "criterion_label" in d.columns:
        d["criterion_short"] = d["criterion_label"]
    else:
        d["criterion_short"] = d["criterion"].str.replace("_", " ").str[:20]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="FPIS", x=d["criterion_short"], y=d["FPIS"], marker_color="#27ae60"))
    fig.add_trace(go.Bar(name="FNIS", x=d["criterion_short"], y=d["FNIS"], marker_color="#c0392b"))
    fig.update_layout(barmode="group", title="Fuzzy Positive / Negative Ideal Solution (FPIS & FNIS)", height=420)
    fig.update_xaxes(tickangle=-30)
    return fig


def fig_topsis_closeness(topsis_df: pd.DataFrame, criteria: list[str]) -> go.Figure:
    if topsis_df is None or topsis_df.empty:
        return _no_data()
    from .config import criterion_display_name

    cols = []
    for c in criteria:
        disp = criterion_display_name(c)
        if disp in topsis_df.columns:
            cols.append(disp)
        elif c in topsis_df.columns:
            cols.append(c)
    if not cols:
        return _no_data()
    sample = topsis_df.sample(min(200, len(topsis_df)), random_state=42)
    fig = px.scatter(
        sample,
        x=cols[0] if cols else "topsis_score",
        y="closeness_coefficient" if "closeness_coefficient" in sample.columns else "topsis_score",
        color="topsis_score",
        title="Criteria vs Closeness Coefficient (sample)",
        height=400,
    )
    return fig


def fig_dqn_train_test_split(dqn_df: pd.DataFrame) -> go.Figure:
    if dqn_df is None or dqn_df.empty or "split" not in dqn_df.columns:
        return _no_data("No train/test split in DQN results")
    agg = dqn_df.groupby("split").agg(
        mean_reward=("reward", "mean"),
        std_reward=("reward", "std"),
        steps=("reward", "count"),
    ).reset_index()
    fig = go.Figure(
        go.Bar(
            x=agg["split"],
            y=agg["mean_reward"],
            error_y=dict(type="data", array=agg["std_reward"].fillna(0)),
            text=[f"{v:.3f}" for v in agg["mean_reward"]],
            textposition="outside",
            marker_color=["#2ecc71", "#e74c3c"],
        )
    )
    fig.update_layout(title="DQN Reward: Training vs Testing customers", yaxis_title="Mean step reward", height=380)
    return fig


def fig_dqn_episode_by_split(dqn_df: pd.DataFrame) -> go.Figure:
    if dqn_df is None or dqn_df.empty or "split" not in dqn_df.columns:
        return _no_data()
    fig = go.Figure()
    for sp, color in [("train", "#2ecc71"), ("test", "#e74c3c")]:
        sub = dqn_df[dqn_df["split"] == sp]
        if sub.empty:
            continue
        by_cust = sub.groupby("customer_id")["reward"].sum().reset_index()
        fig.add_trace(go.Box(y=by_cust["reward"], name=f"{sp} (per customer)", marker_color=color))
    fig.update_layout(title="Total episode reward distribution — Train vs Test", height=400)
    return fig


def _trajectory_slate_product_cols(traj_df: pd.DataFrame) -> list[str]:
    return sorted(
        [c for c in traj_df.columns if c.startswith("slate_product_")],
        key=lambda x: int(x.rsplit("_", 1)[-1]) if x.rsplit("_", 1)[-1].isdigit() else 0,
    )


def _trajectory_primary_action_series(sub: pd.DataFrame) -> pd.Series:
    if "action" in sub.columns:
        return sub["action"]
    if "slate_product_1" in sub.columns:
        return sub["slate_product_1"]
    if "slate" in sub.columns:
        import json

        def _first(s):
            if isinstance(s, str):
                arr = json.loads(s)
                return int(arr[0]) if arr else 0
            return int(s[0]) if len(s) else 0

        return sub["slate"].apply(_first)
    return pd.Series(0, index=sub.index)


def fig_training_trajectory(traj_df: pd.DataFrame, state_cols: list[str], episode: int | None = None) -> go.Figure:
    if traj_df is None or traj_df.empty:
        return _no_data("No training trajectory")
    episodes = sorted(traj_df["episode"].unique())
    ep_pick = episode if episode is not None else episodes[-1]
    return fig_training_trajectory_episode(traj_df, ep_pick, state_cols)


def fig_training_trajectory_episode(traj_df: pd.DataFrame, episode: int, state_cols: list[str]) -> go.Figure:
    if traj_df is None or traj_df.empty:
        return _no_data()
    sub = traj_df[traj_df["episode"] == episode]
    if sub.empty:
        return _no_data(f"No data for episode {episode}")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)
    for c in state_cols:
        if c in sub.columns:
            fig.add_trace(go.Scatter(x=sub["step"], y=sub[c], name=c, mode="lines+markers"), row=1, col=1)
    slate_cols = _trajectory_slate_product_cols(sub)
    if slate_cols:
        for col in slate_cols:
            label = col.replace("_", " ").title()
            fig.add_trace(
                go.Scatter(x=sub["step"], y=sub[col], name=label, mode="markers"),
                row=2,
                col=1,
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=sub["step"],
                y=_trajectory_primary_action_series(sub),
                name="Slate product 1",
                mode="markers",
            ),
            row=2,
            col=1,
        )
    fig.add_trace(go.Bar(x=sub["step"], y=sub["reward"], name="Reward", opacity=0.6), row=2, col=1)
    title_suffix = "slate products & hybrid reward" if slate_cols else "action & reward"
    fig.update_layout(title=f"Episode {episode} — state features, {title_suffix}", height=500)
    return fig


def fig_mode_comparison(
    comp_df: pd.DataFrame,
    metric: str,
    title: str,
    highlight_mode: str = "full_fusion",
) -> go.Figure:
    if comp_df is None or comp_df.empty or metric not in comp_df.columns:
        return _no_data("No mode comparison data")
    d = comp_df.sort_values(metric, ascending=True)
    colors = [
        "#e74c3c" if m == highlight_mode else "#3498db" for m in d["mode"]
    ]
    fig = go.Figure(
        go.Bar(
            x=d[metric],
            y=d["mode_label"] if "mode_label" in d.columns else d["mode"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" if v <= 1 else f"{v:.1f}" for v in d[metric]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=metric.replace("_", " "),
        height=420,
        margin=dict(l=180),
    )
    return fig
