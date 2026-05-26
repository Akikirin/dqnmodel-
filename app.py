"""
Streamlit UI — DQN + Adaptive Fuzzy Recommendation
Tabs: Configuration & Run | Interactive Results (charts)
"""

from __future__ import annotations

import base64
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.analysis_core import (
    _prepare_analysis_context,
    run_all_modes_comparison,
    run_full_analysis_on_frames,
)
from src.charts import (
    fig_adaptive_fuzzy_mf,
    fig_criteria_fuzzy_pie,
    fig_dqn_action_comparison,
    fig_dqn_customer_trajectory,
    fig_dqn_episode_by_split,
    fig_dqn_state_radar,
    fig_far_confidence,
    fig_fpis_fnis,
    fig_far_support_lift,
    fig_kfold_all_models_one_metric,
    fig_kfold_avg_training_progress,
    fig_kfold_cv_by_mode,
    fig_kfold_hybrid_reward_bars_avg,
    fig_kfold_mode_comparison,
    fig_kfold_train_test_bars,
    fig_metrics_cards,
    fig_qvalues_bar,
    fig_topsis_by_step,
    fig_topsis_closeness,
    fig_topsis_distribution,
    fig_topsis_top_products,
    fig_train_test_reward_by_episode,
    fig_training_history,
    fig_training_trajectory_episode,
    fig_mode_comparison,
)
from src.config import (
    ALL_OUTCOME_FEATURES,
    FEATURE_DISPLAY_NAMES,
    STATE_FEATURES,
    TOPSIS_CRITERIA,
    TrainConfig,
    criterion_display_name,
)
from src.far_refit import remine_far_rules
from src.cross_validation import run_kfold_cv
from src.data import load_with_train_test_split
from src.results_loader import (
    is_kfold_run,
    list_compare_modes,
    list_folds,
    list_run_directories,
    aggregate_kfold_training_histories,
    kfold_available_modes,
    kfold_cv_df_for_mode,
    kfold_metrics_for_ui,
    kfold_metric_label,
    load_kfold_fold_mode_details,
    load_kfold_mode_comparison,
    load_kfold_summary,
    load_kfold_training_histories,
    load_result_bundle,
    merge_mode_bundle,
    resolve_results_dir,
)

OUTPUTS_ROOT = ROOT / "outputs"

st.set_page_config(
    page_title="DQN + Fuzzy Recommendation",
    page_icon="🛍️",
    layout="wide",
)

PARAM_LABELS = dict(FEATURE_DISPLAY_NAMES)
TOPSIS_SELECTABLE = list(dict.fromkeys(TOPSIS_CRITERIA + ALL_OUTCOME_FEATURES))

INTEGRATION_MODES = {
    "random_recommend": "Random recommend (lower bound)",
    "baseline_dqn": "Baseline DQN",
    "far_dqn": "Fuzzy rules + DQN",
    "topsis_reward": "TOPSIS reward + DQN",
    "full_fusion": "Full fusion (DQN + FAR + TOPSIS)",
    "topsis_recommend": "TOPSIS recommend product (greedy)",
}

DEFAULT_CSV = (
    ROOT.parent / "data" / "simulated_50_customers_full_data_v2.csv"
)

UI_BACKGROUNDS_DIR = ROOT / "assets" / "backgrounds"
BG_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
BG_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _ensure_backgrounds_dir() -> Path:
    UI_BACKGROUNDS_DIR.mkdir(parents=True, exist_ok=True)
    return UI_BACKGROUNDS_DIR


def _discover_background_images() -> list[Path]:
    _ensure_backgrounds_dir()
    files = [
        p
        for p in UI_BACKGROUNDS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in BG_IMAGE_EXTS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _image_to_data_uri(path: Path) -> str:
    ext = path.suffix.lower()
    mime = BG_MIME.get(ext, "image/jpeg")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _estimate_image_brightness(path: Path) -> float | None:
    """Mean luminance in [0, 1]; None if the image cannot be read."""
    try:
        import matplotlib.image as mpimg

        img = mpimg.imread(str(path))
        if img.ndim >= 3:
            rgb = img[..., :3].astype(float)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
            lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            return float(lum.mean())
        arr = img.astype(float)
        if arr.max() > 1.0:
            arr = arr / 255.0
        return float(arr.mean())
    except Exception:
        return None


def _resolve_text_palette(
    text_theme: str,
    image_path: Path | None,
    overlay_strength: float,
) -> str:
    """
    Return 'light_text' (white words on dark bg) or 'dark_text' (dark words on light bg).
    Auto: black/dark backgrounds → white text.
    """
    if text_theme == "light":
        return "light_text"
    if text_theme == "dark":
        return "dark_text"

    overlay = max(0.0, min(0.85, overlay_strength))
    if image_path is None or not image_path.exists():
        return "light_text"

    brightness = _estimate_image_brightness(image_path)
    if brightness is None:
        return "light_text"

    # Black or very dark picture → white text
    if brightness <= 0.42:
        return "light_text"

    # Overlay darkens what you see behind the panel
    visible_brightness = brightness * (1.0 - overlay * 0.9)
    if visible_brightness < 0.55:
        return "light_text"
    return "dark_text"


def _main_text_css(palette: str) -> str:
    if palette == "light_text":
        fg = "#ffffff"
        muted = "#e2e8f0"
        panel = "rgba(0, 0, 0, 0.52)"
        app_extra = """
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp li {
    color: #ffffff !important;
}
.stTabs [data-baseweb="tab"] {
    color: #ffffff !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: #ffffff !important;
    border-bottom-color: #ffffff !important;
}
"""
    else:
        fg = "#0f172a"
        muted = "#334155"
        panel = "rgba(255, 255, 255, 0.94)"
        app_extra = ""

    selectors = ", ".join(
        [
            ".main .block-container h1",
            ".main .block-container h2",
            ".main .block-container h3",
            ".main .block-container h4",
            ".main .block-container p",
            ".main .block-container label",
            ".main .block-container li",
            ".main .block-container span",
            ".main .block-container .stMarkdown",
            ".main .block-container [data-testid='stMarkdownContainer'] p",
            ".main .block-container [data-testid='stCaptionContainer'] p",
            ".main .block-container [data-testid='stMetricLabel']",
            ".main .block-container [data-testid='stMetricValue']",
            ".main .block-container [data-testid='stWidgetLabel'] p",
            ".main .block-container [data-testid='stTabs'] button p",
        ]
    )
    return f"""
{app_extra}
.main .block-container {{
    background: {panel};
    color: {fg};
    border-radius: 14px;
    padding: 1.25rem 2rem 2rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.18);
    margin-top: 1rem;
    margin-bottom: 2rem;
}}
{selectors} {{
    color: {fg} !important;
}}
.main .block-container [data-testid="stCaptionContainer"] p {{
    color: {muted} !important;
}}
"""


def _build_background_css(
    image_path: Path | None,
    overlay_strength: float = 0.45,
    text_theme: str = "auto",
) -> str:
    overlay = max(0.0, min(0.85, overlay_strength))
    if image_path is not None and image_path.exists():
        uri = _image_to_data_uri(image_path)
        app_bg = (
            f'background-image: linear-gradient(rgba(15, 23, 42, {overlay}), '
            f'rgba(15, 23, 42, {overlay})), url("{uri}");'
            "background-size: cover;"
            "background-position: center;"
            "background-attachment: fixed;"
            "background-repeat: no-repeat;"
        )
    else:
        app_bg = (
            "background: linear-gradient(160deg, #0f172a 0%, #1e3a5f 40%, "
            "#134e4a 70%, #0f766e 100%);"
            "background-attachment: fixed;"
        )
    palette = _resolve_text_palette(text_theme, image_path, overlay_strength)
    sidebar_fg = "#ffffff" if palette == "light_text" else "#0f172a"
    sidebar_bg = (
        "rgba(0, 0, 0, 0.78)"
        if palette == "light_text"
        else "rgba(255, 255, 255, 0.92)"
    )
    return f"""
<style>
.stApp {{
    {app_bg}
}}
[data-testid="stHeader"] {{
    background: rgba(15, 23, 42, 0.9);
}}
[data-testid="stSidebar"] {{
    background: {sidebar_bg};
}}
[data-testid="stSidebar"] * {{
    color: {sidebar_fg} !important;
}}
{_main_text_css(palette)}
</style>
"""


def _inject_ui_background(
    enabled: bool,
    image_path: Path | None = None,
    overlay_strength: float = 0.45,
    text_theme: str = "auto",
) -> None:
    if enabled:
        st.markdown(
            _build_background_css(
                image_path,
                overlay_strength,
                text_theme=text_theme,
            ),
            unsafe_allow_html=True,
        )


def _save_uploaded_background(uploaded) -> Path:
    _ensure_backgrounds_dir()
    ext = Path(uploaded.name).suffix.lower()
    if ext not in BG_IMAGE_EXTS:
        ext = ".jpg"
    dest = UI_BACKGROUNDS_DIR / f"user_background{ext}"
    dest.write_bytes(uploaded.getvalue())
    return dest


def _init_session():
    for k, v in {
        "run_complete": False,
        "out_dir": None,
        "summary": None,
        "mode_comparison": None,
        "cv_df": None,
        "use_kfold": False,
        "ui_background": False,
        "ui_background_image": None,
        "ui_background_overlay": 0.45,
        "ui_text_theme": "auto",
        "status_log": [],
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _log(msg: str):
    st.session_state.status_log.append(msg)


def _load_raw_data(uploaded, path_str: str) -> pd.DataFrame:
    if uploaded is not None:
        return pd.read_csv(uploaded)
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    return pd.read_csv(p)


def _run_pipeline(raw_df: pd.DataFrame, cfg: TrainConfig, use_kfold: bool) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUTS_ROOT / f"run_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = st.progress(0, text="Starting...")
    status = st.empty()

    def cb(msg):
        _log(msg)
        status.info(msg)

    if use_kfold:
        label = (
            f"{cfg.n_folds}-fold CV × all 5 modes"
            if cfg.compare_all_modes
            else f"{cfg.n_folds}-fold cross-validation"
        )
        cb(f"Running {label}...")
        progress.progress(15)
        cv_df = run_kfold_cv(raw_df, cfg, out_dir, progress_callback=cb)
        st.session_state.cv_df = cv_df
        st.session_state.mode_comparison = (
            pd.read_csv(out_dir / "kfold_mode_comparison.csv")
            if (out_dir / "kfold_mode_comparison.csv").exists()
            else None
        )
        folds = list_folds(out_dir)
        st.session_state.active_fold = folds[-1] if folds else 1
        progress.progress(100)
        if cfg.compare_all_modes:
            status.success(
                "K-fold × compare-all complete. See **K-fold summary** for mean±std per mode; "
                "pick a fold for detailed charts."
            )
        else:
            status.success(
                "K-fold complete. Open **Interactive Results** and pick a fold to explore FAR / TOPSIS / DQN charts."
            )
        return out_dir

    cb("Splitting train / test customers...")
    progress.progress(10)
    states_df, outcomes_df, catalog, interactions_df, meta, train_ids, test_ids = (
        load_with_train_test_split(raw_df, cfg.train_pct, cfg.test_pct, cfg.seed)
    )
    cb(f"Train: {len(train_ids)} customers | Test: {len(test_ids)} customers")
    progress.progress(25)

    if cfg.compare_all_modes:
        ctx = _prepare_analysis_context(
            cfg=cfg,
            states_df=states_df,
            outcomes_df=outcomes_df,
            catalog=catalog,
            interactions_df=interactions_df,
            meta=meta,
            out_dir=out_dir,
            train_customer_ids=train_ids,
            test_customer_ids=test_ids,
            progress_callback=cb,
        )
        progress.progress(35)
        summary = run_all_modes_comparison(cfg, ctx, out_dir, progress_callback=cb)
        st.session_state.mode_comparison = pd.read_csv(out_dir / "mode_comparison.csv")
    else:
        summary = run_full_analysis_on_frames(
            cfg=cfg,
            states_df=states_df,
            outcomes_df=outcomes_df,
            catalog=catalog,
            interactions_df=interactions_df,
            meta=meta,
            out_dir=out_dir,
            train_customer_ids=train_ids,
            test_customer_ids=test_ids,
            progress_callback=cb,
        )
        st.session_state.mode_comparison = None

    st.session_state.summary = summary
    st.session_state.cv_df = None
    st.session_state.active_fold = None
    progress.progress(100)
    status.success("Analysis complete. See **Interactive Results** tab.")
    return out_dir


def _render_interactive_results(run_dir: Path):
    """Render all result charts from run_dir (handles K-fold subfolders)."""
    uid = run_dir.name.replace(" ", "_")

    def _chart(fig, name: str) -> None:
        st.plotly_chart(fig, use_container_width=True, key=f"plot_{uid}_{name}")

    kfold = is_kfold_run(run_dir)
    cv_df = st.session_state.cv_df
    if cv_df is None:
        cv_df = load_kfold_summary(run_dir)

    st.markdown("### Run overview")
    if kfold:
        st.info(
            "This is a **K-fold** run. Detailed FAR / TOPSIS / DQN charts live inside each `fold_*` folder. "
            "Use the fold selector below."
        )
        folds = list_folds(run_dir)
        view_mode = st.radio(
            "View mode",
            ["K-fold summary", "Single fold details"],
            horizontal=True,
            key=f"{uid}_view_mode",
        )
        if view_mode == "K-fold summary":
            fold_mode_df = load_kfold_fold_mode_details(run_dir)
            available_modes = kfold_available_modes(fold_mode_df)
            if not available_modes and cv_df is not None and "integration_mode" in cv_df.columns:
                mode_val = cv_df["integration_mode"].dropna().iloc[0]
                available_modes = [str(mode_val)]
            if not available_modes:
                available_modes = ["full_fusion"]

            metric_options = kfold_metrics_for_ui()
            metric_keys = [m[0] for m in metric_options]

            col_m, col_metric, col_view = st.columns(3)
            with col_m:
                default_mode = "full_fusion" if "full_fusion" in available_modes else available_modes[0]
                model_pick = st.selectbox(
                    "Model",
                    available_modes,
                    index=available_modes.index(default_mode),
                    format_func=lambda m: INTEGRATION_MODES.get(m, m),
                    key=f"{uid}_kfold_model",
                )
            with col_metric:
                metric_pick = st.selectbox(
                    "Test metric",
                    metric_keys,
                    index=metric_keys.index("test_reward_mean"),
                    format_func=kfold_metric_label,
                    key=f"{uid}_kfold_metric",
                )
            with col_view:
                show_all_metrics = st.checkbox(
                    "Show all test metrics",
                    value=True,
                    key=f"{uid}_kfold_show_all",
                )

            mode_cv_df = kfold_cv_df_for_mode(fold_mode_df, cv_df, model_pick)
            mode_label = INTEGRATION_MODES.get(model_pick, model_pick)

            if mode_cv_df is not None and not mode_cv_df.empty:
                c1, c2 = st.columns(2)
                with c1:
                    _chart(
                        fig_kfold_cv_by_mode(
                            mode_cv_df,
                            selected_mode=model_pick,
                            selected_metric=metric_pick,
                            show_all_test_metrics=show_all_metrics,
                            mode_label=mode_label,
                        ),
                        "kfold_cv",
                    )
                with c2:
                    _chart(
                        fig_kfold_train_test_bars(mode_cv_df, mode_label=mode_label),
                        "kfold_train_test",
                    )

                if fold_mode_df is not None and not show_all_metrics:
                    _chart(
                        fig_kfold_all_models_one_metric(fold_mode_df, metric=metric_pick),
                        "kfold_all_models_metric",
                    )

                if fold_mode_df is not None and model_pick in fold_mode_df["mode"].values:
                    sub = fold_mode_df[fold_mode_df["mode"] == model_pick]
                    mr = {
                        "test_reward_mean": sub["test_reward_mean"].mean(),
                        "test_topsis_top5_hit_rate": sub["test_topsis_top5_hit_rate"].mean()
                        if "test_topsis_top5_hit_rate" in sub.columns
                        else None,
                        "test_slate_hybrid_hit_rate": sub["test_slate_hybrid_hit_rate"].mean()
                        if "test_slate_hybrid_hit_rate" in sub.columns
                        else None,
                    }
                elif cv_df is not None:
                    mean_row = cv_df[cv_df["fold"].astype(str).str.upper() == "MEAN"]
                    mr = mean_row.iloc[0].to_dict() if not mean_row.empty else {}
                else:
                    mr = {}

                if mr:
                    st.markdown(f"**Average across folds — {mode_label}**")
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.metric("Test reward (mean)", f"{mr.get('test_reward_mean', 0):.3f}")
                    with m2:
                        top5 = mr.get("test_topsis_top5_hit_rate")
                        if top5 is not None and not pd.isna(top5):
                            st.metric("TOPSIS top-5 hit rate", f"{float(top5) * 100:.1f}%")
                    with m3:
                        hybrid = mr.get("test_slate_hybrid_hit_rate")
                        if hybrid is not None and not pd.isna(hybrid):
                            st.metric("Hybrid hit rate", f"{float(hybrid) * 100:.1f}%")
            elif cv_df is not None:
                st.warning("No per-fold data for the selected model.")

            histories = load_kfold_training_histories(run_dir, model_pick)
            agg_hist = aggregate_kfold_training_histories(histories)
            st.markdown("#### Average DQN training progress")
            if model_pick == "random_recommend":
                st.caption("Random recommend is not trained — no learning curve.")
            elif agg_hist is not None and not agg_hist.empty:
                _chart(
                    fig_kfold_avg_training_progress(agg_hist, mode_label),
                    "kfold_avg_train",
                )
            else:
                st.caption("No training history found for this model across folds.")

            kfold_mode_comp = load_kfold_mode_comparison(run_dir)
            if kfold_mode_comp is not None and not kfold_mode_comp.empty:
                st.markdown("### K-fold average by integration mode")
                if fold_mode_df is not None and not fold_mode_df.empty:
                    _chart(
                        fig_kfold_hybrid_reward_bars_avg(fold_mode_df),
                        "kfold_hybrid_bars_avg",
                    )
                avg_metric = st.selectbox(
                    "Metric for comparison",
                    metric_keys,
                    index=metric_keys.index("test_reward_mean"),
                    format_func=kfold_metric_label,
                    key=f"{uid}_kfold_avg_metric",
                )
                st.caption(
                    "Mean ± std across folds. Red = proposed **full_fusion**. "
                    "Default metric is **test reward** (hybrid)."
                )
                _chart(
                    fig_kfold_mode_comparison(kfold_mode_comp, metric=avg_metric),
                    "kfold_mode_comp",
                )
                if fold_mode_df is not None and avg_metric != "test_reward_mean":
                    _chart(
                        fig_kfold_all_models_one_metric(fold_mode_df, metric=avg_metric),
                        "kfold_avg_all_models_lines",
                    )
                elif fold_mode_df is not None and avg_metric == "test_reward_mean":
                    st.caption(
                        "Per-fold hybrid reward by model is shown above (bars = folds, line = average). "
                        "Use another metric for the per-fold line comparison chart."
                    )
                mean_col = f"{avg_metric}_mean"
                std_col = f"{avg_metric}_std"
                show_kcols = [
                    c
                    for c in dict.fromkeys(
                        [
                            "mode_label",
                            "n_folds",
                            mean_col,
                            std_col,
                            "rank_test_reward",
                            "rank_test_hybrid",
                            "rank_test_top5",
                            "test_reward_mean_mean",
                            "test_reward_mean_std",
                            "test_topsis_top5_hit_rate_mean",
                            "test_topsis_top5_hit_rate_std",
                            "test_slate_hybrid_hit_rate_mean",
                        ]
                    )
                    if c in kfold_mode_comp.columns
                ]
                st.dataframe(kfold_mode_comp[show_kcols], hide_index=True, use_container_width=True)
            st.caption("Switch to **Single fold details** to see DQN, TOPSIS, and FAR charts for one fold.")
            return

        fold = st.selectbox("Select fold", folds, index=len(folds) - 1, key=f"{uid}_fold")
        results_dir = resolve_results_dir(run_dir, fold=fold)
        uid = results_dir.name.replace(" ", "_")  # fold_1 etc.
        st.caption(f"Showing charts from: `{results_dir.relative_to(ROOT)}`")
    else:
        results_dir = run_dir

    bundle = load_result_bundle(results_dir)
    summary = bundle.get("summary") or st.session_state.summary

    compare_modes = list_compare_modes(results_dir)
    if compare_modes:
        default_mode = "full_fusion" if "full_fusion" in compare_modes else compare_modes[0]
        mode_pick = st.selectbox(
            "Integration mode (training / DQN charts)",
            compare_modes,
            index=compare_modes.index(default_mode),
            format_func=lambda m: INTEGRATION_MODES.get(m, m),
            key=f"{uid}_compare_mode",
        )
        bundle = merge_mode_bundle(bundle, results_dir / "modes" / mode_pick)
        st.caption(f"Mode-specific charts from: `{(results_dir / 'modes' / mode_pick).relative_to(ROOT)}`")

    mode_comp = bundle.get("mode_comparison")
    if mode_comp is None:
        mode_comp = st.session_state.get("mode_comparison")
    mode_meta = bundle.get("mode_comparison_meta")

    if summary:
        _chart(fig_metrics_cards(summary), "metrics_cards")
    if summary or bundle.get("training_history") is not None:
        _chart(
            fig_train_test_reward_by_episode(bundle.get("training_history"), summary),
            "train_test_episode",
        )
        dqn_ov = bundle.get("dqn_results")
        if dqn_ov is not None and not dqn_ov.empty:
            _chart(fig_dqn_action_comparison(dqn_ov), "overview_dqn_gauge")

    if mode_comp is not None and not mode_comp.empty:
        st.markdown("### Integration mode comparison (test customers)")
        st.caption(
            "Higher is better. Red bar = proposed **full_fusion**. "
            "Ranking: test hybrid reward, then hybrid hit rate. "
            "**Random recommend** is the chance lower bound."
        )
        if mode_meta:
            wins = mode_meta.get("proposed_wins_primary", mode_meta.get("proposed_wins_reward", False))
            best = mode_meta.get("best_mode_primary", mode_meta.get("best_mode_reward", "?"))
            st.write(
                f"Best on test reward: **{best}** · "
                f"Proposed full_fusion wins: **{'Yes' if wins else 'No'}**"
            )
        c1, c2 = st.columns(2)
        with c1:
            _chart(
                fig_mode_comparison(
                    mode_comp,
                    "test_reward_mean",
                    "Test: mean episode reward (hybrid)",
                ),
                "mode_comp_reward",
            )
        with c2:
            _chart(
                fig_mode_comparison(
                    mode_comp,
                    "test_slate_hybrid_hit_rate",
                    "Test: hybrid hit rate",
                ),
                "mode_comp_hybrid",
            )
        show_cols = [
            c
            for c in dict.fromkeys(
                [
                    "mode_label",
                    "test_reward_mean",
                    "rank_test_reward",
                    "test_slate_hybrid_hit_rate",
                    "rank_test_hybrid",
                    "test_topsis_top5_hit_rate",
                    "rank_test_top5",
                    "train_test_reward_gap",
                ]
            )
            if c in mode_comp.columns
        ]
        st.dataframe(mode_comp[show_cols], hide_index=True, use_container_width=True)

    sec_train, sec_dqn, sec_topsis, sec_far, sec_fuzzy = st.tabs(
        ["Training (state & actions)", "DQN (train / test)", "Fuzzy TOPSIS", "Fuzzy rules (FAR)", "Adaptive fuzzy"]
    )

    state_cols = summary.get("state_features", STATE_FEATURES) if summary else STATE_FEATURES
    criteria_cols = summary.get("reward_criteria", TOPSIS_CRITERIA) if summary else TOPSIS_CRITERIA

    with sec_train:
        st.markdown("**Training phase** — state vectors and actions while the agent learns (training customers only).")
        hist = bundle.get("training_history")
        traj = bundle.get("training_trajectory")
        if hist is not None:
            _chart(fig_training_history(hist), "train_history")
        if traj is not None and not traj.empty:
            eps = sorted(traj["episode"].unique())
            ep_sel = st.selectbox(
                "Training episode to inspect", eps, index=len(eps) - 1, key=f"{uid}_tr_ep"
            )
            _chart(
                fig_training_trajectory_episode(traj, int(ep_sel), state_cols),
                "train_trajectory",
            )
            st.caption(
                "Top panel: psychological state (normalized). Bottom: slate product IDs (per step) and hybrid reward."
            )
        elif hist is None:
            st.warning("Re-run analysis to generate `dqn_training_trajectory.csv`.")

    with sec_dqn:
        st.markdown("**Validation** — model evaluated on **training customers** vs **held-out test customers**.")
        dqn_df = bundle.get("dqn_results")
        train_df = bundle.get("dqn_train")
        test_df = bundle.get("dqn_test")
        if train_df is not None and test_df is not None:
            dqn_df = pd.concat([train_df, test_df], ignore_index=True)
        elif test_df is not None:
            dqn_df = test_df
        q_df = bundle.get("q_values")
        hist = bundle.get("training_history")

        if hist is not None:
            _chart(
                fig_train_test_reward_by_episode(hist, summary),
                "dqn_train_test_line",
            )

        if dqn_df is None or dqn_df.empty:
            if hist is None:
                st.warning("No DQN results. Re-run analysis or select a K-fold subfolder.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                _chart(fig_dqn_episode_by_split(dqn_df), "dqn_box")
            with c2:
                _chart(fig_dqn_action_comparison(dqn_df), "dqn_tab_gauge")

            split_pick = st.radio(
                "Customer split", ["all", "train", "test"], horizontal=True, key=f"{uid}_dqn_split"
            )
            view = dqn_df if split_pick == "all" else dqn_df[dqn_df["split"] == split_pick]

            if "customer_code" in view.columns:
                cust_col = "customer_code"
            else:
                cust_col = "customer_id"
            customers = sorted(view[cust_col].dropna().unique())
            cust = st.selectbox("Customer", customers, key=f"{uid}_dqn_cust")
            steps = sorted(view[view[cust_col] == cust]["step"].unique())
            step = st.selectbox("Step", steps, key=f"{uid}_dqn_step")

            r1, r2 = st.columns(2)
            with r1:
                _chart(fig_dqn_customer_trajectory(view, cust), "dqn_traj")
            with r2:
                _chart(fig_dqn_state_radar(view, cust, int(step)), "dqn_radar")

            if q_df is not None:
                row0 = view[view[cust_col] == cust].iloc[0]
                _chart(fig_qvalues_bar(q_df, int(row0["customer_id"]), int(step)), "dqn_qvals")

    with sec_topsis:
        topsis_df = bundle.get("topsis")
        fpis_df = bundle.get("topsis_fpis_fnis")
        st.markdown(
            "**Fuzzy TOPSIS** ranks all **150 products per customer**. "
            "**topsis_score** (0–1 within customer): **1.0 = best** product for that customer after rescaling. "
            "**topsis_rank**: place **1 = best**, 2 = second, … (not a percentage). "
            "**closeness_raw**: original TOPSIS closeness before rescaling."
        )
        if summary:
            m1, m2, m3 = st.columns(3)
            with m1:
                sat = summary.get("topsis_score_saturation_pct")
                if sat is not None:
                    st.metric("Customers with raw closeness ≈ 1", f"{sat * 100:.0f}%")
            with m2:
                spread = summary.get("topsis_mean_score_spread")
                if spread is not None:
                    st.metric("Mean score spread (max−min)", f"{spread:.2f}")
            with m3:
                tied = summary.get("topsis_n_tied_at_top")
                if tied is not None:
                    st.metric("Avg products tied at top (raw)", f"{tied:.1f}")
            if summary.get("slate_reward_mode"):
                st.caption(
                    f"Slate **{summary.get('slate_size', 5)}** · reward **{summary.get('slate_reward_mode')}** · "
                    f"hybrid hit rate (test) **{summary.get('test_slate_hybrid_hit_rate', 0) * 100:.1f}%** · "
                    f"TOPSIS top-5 overlap **{summary.get('test_topsis_top5_hit_rate', 0) * 100:.1f}%**"
                )
        topsis_top5 = bundle.get("topsis_top5_customer")
        if topsis_top5 is not None and not topsis_top5.empty:
            st.markdown("#### TOPSIS top-5 per customer")
            show5 = [
                c
                for c in [
                    "customer_code",
                    "rank_in_slate",
                    "product_code",
                    "topsis_score",
                    "closeness_raw",
                ]
                if c in topsis_top5.columns
            ]
            st.dataframe(topsis_top5[show5].head(50), hide_index=True, use_container_width=True)
        if summary and summary.get("test_reward_mean") == 0:
            st.info(
                "If rewards are all 0, re-run **Run analysis** (old pipeline). "
                "If every topsis_score is 1.0, re-run after the score-spread fix."
            )
        topsis_best = bundle.get("topsis_best_customer")
        if topsis_df is None:
            st.warning("No TOPSIS results in this folder.")
        else:
            if topsis_best is not None and not topsis_best.empty:
                st.markdown("#### Recommended product per customer (TOPSIS)")
                show_best = [
                    c
                    for c in [
                        "customer_code",
                        "customer_id",
                        "product_code",
                        "product_id",
                        "topsis_score",
                        "closeness_raw",
                        "topsis_rank",
                    ]
                    if c in topsis_best.columns
                ]
                disp_best = topsis_best[show_best].copy()
                if "topsis_rank" in disp_best.columns:
                    disp_best["topsis_rank"] = disp_best["topsis_rank"].astype(int)
                st.caption(
                    "Only the recommended row has topsis_score = 1.0. "
                    "topsis_rank = 1 means first place among 150 products."
                )
                st.dataframe(disp_best.head(50), hide_index=True, use_container_width=True)

            if fpis_df is not None:
                _chart(fig_fpis_fnis(fpis_df), "topsis_fpis_fnis")
                with st.expander("FPIS / FNIS values (table)"):
                    st.dataframe(fpis_df, hide_index=True, use_container_width=True)

            _chart(fig_topsis_distribution(topsis_df), "topsis_dist")
            if "closeness_coefficient" in topsis_df.columns:
                _chart(fig_topsis_closeness(topsis_df, criteria_cols), "topsis_cc")

            cust_ids = sorted(topsis_df["customer_id"].unique())
            cid = st.selectbox("Customer (TOPSIS)", cust_ids, key=f"{uid}_top_cid")
            c1, c2 = st.columns(2)
            with c1:
                _chart(fig_topsis_by_step(topsis_df, cid), "topsis_step")
            with c2:
                _chart(fig_topsis_top_products(topsis_df, cid, step=None), "topsis_products")

            st.markdown("**TOPSIS recommended product (highest score) for this customer:**")
            cust_sub = topsis_df[topsis_df["customer_id"] == cid]
            if not cust_sub.empty:
                best_row = cust_sub.loc[cust_sub["topsis_score"].idxmax()]
                rec_cols = [
                    c
                    for c in [
                        "product_code",
                        "product_id",
                        "topsis_score",
                        "closeness_raw",
                        "topsis_rank",
                        "distance_to_FPIS",
                        "distance_to_FNIS",
                    ]
                    if c in best_row.index
                ]
                rec_df = pd.DataFrame([best_row[rec_cols]])
                if "topsis_rank" in rec_df.columns:
                    rec_df["topsis_rank"] = rec_df["topsis_rank"].astype(int)
                st.dataframe(rec_df, hide_index=True, use_container_width=True)

            st.markdown("**Criteria & fuzzy class (H/M/L) for recommended product:**")
            row_sub = cust_sub.loc[cust_sub["topsis_score"].idxmax()].to_frame().T if not cust_sub.empty else pd.DataFrame()
            if not row_sub.empty:
                show_p = []
                for c in criteria_cols:
                    disp = criterion_display_name(c)
                    if disp in row_sub.columns:
                        show_p.append(disp)
                    elif c in row_sub.columns:
                        show_p.append(c)
                    hml_col = f"{disp}_fuzzy_HML"
                    if hml_col in row_sub.columns:
                        show_p.append(hml_col)
                    elif f"{c}_fuzzy_HML" in row_sub.columns:
                        show_p.append(f"{c}_fuzzy_HML")
                show_p += [
                    "topsis_score",
                    "closeness_raw",
                    "closeness_coefficient",
                    "distance_to_FPIS",
                    "distance_to_FNIS",
                ]
                show_p = [c for c in show_p if c in row_sub.columns]
                st.dataframe(row_sub[show_p].T, use_container_width=True)

    with sec_far:
        st.markdown(
            "**Fuzzy Association Rules** — "
            "If (eye_fixation_time | product_interaction_time | immersive_time | avatar_interaction_time) "
            "is (H|M|L), Then (purchase_intention) is (H|M|L). Values below 0 are clipped to 0 before mining."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            sup = st.slider("Min support", 0.01, 0.5, 0.04, 0.01, key=f"{uid}_far_sup")
        with c2:
            conf = st.slider("Min confidence", 0.2, 1.0, 0.85, 0.05, key=f"{uid}_far_conf")
        with c3:
            max_items = st.selectbox("Max itemset size", [1, 2, 3, 4], index=3, key=f"{uid}_far_k")

        rules = bundle.get("far_rules")
        if (results_dir / "interactions_processed.csv").exists():
            if st.button("Re-mine rules with thresholds above", key=f"{uid}_far_remine"):
                try:
                    rules = remine_far_rules(results_dir, sup, conf, state_cols, max_itemset_size=max_items)
                    st.success(f"Found {len(rules)} rules.")
                except Exception as e:
                    st.error(str(e))

        if rules is None or (hasattr(rules, "empty") and rules.empty):
            st.warning("No rules at current thresholds. Lower support/confidence or re-run analysis.")
        else:
            size_filter = st.multiselect(
                "Filter by itemset size",
                sorted(rules["itemset_size"].unique()),
                default=sorted(rules["itemset_size"].unique()),
                key=f"{uid}_far_size",
            )
            show_rules = rules[rules["itemset_size"].isin(size_filter)] if size_filter else rules

            _chart(fig_far_confidence(show_rules), "far_conf")
            _chart(fig_far_support_lift(show_rules), "far_lift")

            st.markdown("#### Fuzzy rules (H = High, M = Medium, L = Low)")
            for _, r in show_rules.head(40).iterrows():
                txt = r.get("fuzzy_rule", r.get("rule", ""))
                st.markdown(
                    f"- **{txt}**  \n"
                    f"  support={r['support']:.3f}, confidence={r['confidence']:.3f}, lift={r.get('lift', 0):.2f}"
                )

    with sec_fuzzy:
        fdf = bundle.get("fuzzy_classes")
        if fdf is None:
            st.warning("No adaptive fuzzy class definitions.")
        else:
            param = st.selectbox("Parameter", sorted(fdf["parameter"].unique()), key=f"{uid}_fuzzy_param")
            _chart(fig_adaptive_fuzzy_mf(fdf, param), "adaptive_mf")
            with st.expander("Fuzzy class table (reference)"):
                st.dataframe(
                    fdf[fdf["parameter"] == param][
                        ["fuzzy_class", "mf_a", "mf_b", "mf_c", "p10", "p50", "p90"]
                    ],
                    hide_index=True,
                )


_init_session()

with st.sidebar:
    st.markdown("### Appearance")
    uploaded_bg = st.file_uploader(
        "Your background picture",
        type=["png", "jpg", "jpeg", "webp", "gif"],
        help="Upload an image, then click Apply background.",
    )
    if uploaded_bg is not None:
        saved = _save_uploaded_background(uploaded_bg)
        st.session_state.ui_background_image = str(saved)
        st.image(str(saved), caption="Preview", use_container_width=True)

    saved_images = _discover_background_images()
    if saved_images:
        labels = [p.name for p in saved_images]
        current = st.session_state.ui_background_image
        try:
            default_idx = labels.index(Path(current).name) if current else 0
        except ValueError:
            default_idx = 0
        pick = st.selectbox(
            "Saved pictures",
            labels,
            index=default_idx,
            help="Or copy a file into assets/backgrounds/ on disk.",
        )
        st.session_state.ui_background_image = str(
            UI_BACKGROUNDS_DIR / pick
        )

    st.session_state.ui_background_overlay = st.slider(
        "Dark overlay (readability)",
        min_value=0.0,
        max_value=0.75,
        value=float(st.session_state.ui_background_overlay),
        step=0.05,
    )

    _text_labels = {
        "auto": "Auto (white on dark picture)",
        "light": "White text (dark background)",
        "dark": "Dark text (bright background)",
    }
    _theme_keys = list(_text_labels.keys())
    _cur_theme = st.session_state.ui_text_theme
    if _cur_theme not in _theme_keys:
        _cur_theme = "auto"
    st.session_state.ui_text_theme = st.selectbox(
        "Text colors",
        _theme_keys,
        index=_theme_keys.index(_cur_theme),
        format_func=lambda k: _text_labels[k],
        help="Auto picks light or dark text from your picture brightness.",
    )

    bg_active = st.session_state.ui_background
    if st.button(
        "Remove background" if bg_active else "Apply background",
        use_container_width=True,
        key="toggle_ui_background",
    ):
        st.session_state.ui_background = not bg_active
        st.rerun()
    if bg_active:
        img_name = (
            Path(st.session_state.ui_background_image).name
            if st.session_state.ui_background_image
            else "gradient"
        )
        _bg_for_palette = (
            Path(st.session_state.ui_background_image)
            if st.session_state.ui_background_image
            else None
        )
        _palette = _resolve_text_palette(
            st.session_state.ui_text_theme,
            _bg_for_palette if _bg_for_palette and _bg_for_palette.exists() else None,
            st.session_state.ui_background_overlay,
        )
        _palette_label = "white text" if _palette == "light_text" else "dark text"
        st.caption(f"Background on — {img_name} · {_palette_label}")
    else:
        st.caption("Upload a picture, then apply the background.")

_bg_path = (
    Path(st.session_state.ui_background_image)
    if st.session_state.ui_background_image
    else None
)
_inject_ui_background(
    st.session_state.ui_background,
    image_path=_bg_path if _bg_path and _bg_path.exists() else None,
    overlay_strength=st.session_state.ui_background_overlay,
    text_theme=st.session_state.ui_text_theme,
)

st.title("DQN + Adaptive Fuzzy Recommendation")
st.caption("Metaverse product recommendation — interactive FAR, TOPSIS & DQN results")

tab_config, tab_results = st.tabs(["Configuration & Run", "Interactive Results"])

# ─── Configuration & Run ───────────────────────────────────────
with tab_config:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Data input")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        path_str = st.text_input("Or local CSV path", value=str(DEFAULT_CSV))

        st.subheader("Train / test split")
        train_pct = st.slider("Training data (%)", 50, 90, 80, 5)
        st.info(f"Testing data: **{100 - train_pct}%** (customer hold-out)")

        use_kfold = st.checkbox("5-fold cross-validation", value=False, key="use_kfold_cb")
        if use_kfold:
            st.caption(
                "Each fold uses a different customer hold-out. "
                "Open **Interactive Results → K-fold summary** for average performance."
            )

    with col_r:
        st.subheader("Training")
        episodes = st.number_input("Training epochs", 20, 10000, 80, 10)
        max_steps = st.number_input("Max steps per episode", 5, 50, 20, 1)

        state_selected = st.multiselect(
            "State features",
            STATE_FEATURES,
            default=STATE_FEATURES,
            format_func=lambda x: PARAM_LABELS.get(x, x),
        )
        criteria_selected = st.multiselect(
            "TOPSIS criteria (from data file)",
            TOPSIS_SELECTABLE,
            default=TOPSIS_CRITERIA,
            format_func=lambda x: PARAM_LABELS.get(x, x),
        )
        compare_all_modes = st.checkbox(
            "Compare all integration modes (5× training time)",
            value=False,
            help=(
                "Trains and evaluates random_recommend (no training), baseline_dqn, "
                "far_dqn, topsis_reward, and full_fusion."
            ),
        )
        if use_kfold and compare_all_modes:
            st.warning(
                "**5 folds × 5 modes** — about **25×** a single training run "
                "(random mode skips training). "
                "Use for thesis-level average performance; expect long runtime."
            )
        elif compare_all_modes:
            st.info(
                "Ablation ladder: random → DQN → +FAR → +TOPSIS reward → full fusion. "
                "Shared hybrid reward for all modes."
            )
        if compare_all_modes:
            integration_mode = "full_fusion"
        else:
            integration_mode = st.selectbox(
                "Integration mode",
                [
                    "random_recommend",
                    "baseline_dqn",
                    "far_dqn",
                    "topsis_reward",
                    "full_fusion",
                    "topsis_recommend",
                ],
                format_func=lambda k: INTEGRATION_MODES[k],
            )
        slate_size = st.number_input(
            "Slate size (products shown per step)",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )
        st.caption(
            "Hybrid reward: max TOPSIS score among slate items with high purchase intention "
            "(proxy for customer buys one of the shown products)."
        )

    with st.expander("Advanced"):
        c1, c2, c3 = st.columns(3)
        with c1:
            lr = st.number_input("Learning rate", 0.0001, 0.01, 0.001, 0.0001, format="%.4f")
            batch_size = st.selectbox("Batch size", [32, 64, 128], index=1)
        with c2:
            hidden_dim = st.selectbox("Hidden dim", [64, 128, 256], index=1)
            far_support = st.number_input("FAR min support", 0.005, 0.1, 0.015, 0.005, format="%.3f")
        with c3:
            far_conf = st.number_input("FAR min confidence", 0.2, 0.9, 0.4, 0.05)
            seed = st.number_input("Seed", 0, 9999, 42)
        slate_reward_mode = st.selectbox(
            "Slate reward mode",
            ["hybrid", "binary_h", "topsis_mean"],
            index=0,
            help="hybrid = paper default; topsis_mean = ablation baseline",
        )
        pi_threshold = st.slider(
            "High purchase-intention threshold",
            0.5,
            0.9,
            0.66,
            0.01,
        )
        eval_every = st.number_input(
            "Validation every N episodes",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            help="Greedy train/test reward logged during training for the line chart.",
        )

    if st.button("Run analysis", type="primary", use_container_width=True):
        if not state_selected or not criteria_selected:
            st.error("Select at least one state feature and one criterion.")
        else:
            try:
                raw_df = _load_raw_data(uploaded, path_str)
                st.success(f"Loaded {len(raw_df):,} rows · {raw_df['customer_id'].nunique()} customers")
                cfg = TrainConfig(
                    episodes=int(episodes),
                    max_steps=int(max_steps),
                    train_pct=float(train_pct),
                    test_pct=float(100 - train_pct),
                    n_folds=5,
                    lr=float(lr),
                    batch_size=int(batch_size),
                    hidden_dim=int(hidden_dim),
                    seed=int(seed),
                    far_min_support=float(far_support),
                    far_min_confidence=float(far_conf),
                    integration_mode=integration_mode,
                    compare_all_modes=compare_all_modes,
                    state_features=state_selected,
                    reward_criteria=criteria_selected,
                    slate_size=int(slate_size),
                    slate_reward_mode=slate_reward_mode,
                    purchase_intention_high_threshold=float(pi_threshold),
                    eval_every=int(eval_every),
                )
                st.session_state.status_log = []
                run_kfold = use_kfold
                out_dir = _run_pipeline(raw_df, cfg, run_kfold)
                st.session_state.out_dir = str(out_dir)
                st.session_state.run_complete = True
                st.session_state.use_kfold = run_kfold
                if not use_kfold and (out_dir / "analysis_summary.json").exists():
                    st.session_state.summary = json.loads(
                        (out_dir / "analysis_summary.json").read_text(encoding="utf-8")
                    )
                else:
                    st.session_state.summary = None
            except Exception as e:
                st.error(str(e))
                st.exception(e)

    if st.session_state.status_log:
        with st.expander("Run log"):
            for line in st.session_state.status_log:
                st.text(line)

# ─── Interactive Results ─────────────────────────────────────
with tab_results:
    runs = list_run_directories(OUTPUTS_ROOT)
    run_options = {p.name: p for p in runs}

    if not runs and not st.session_state.run_complete:
        st.warning("Run an analysis first, or place outputs under `outputs/run_*`.")
    else:
        default_name = Path(st.session_state.out_dir).name if st.session_state.out_dir else runs[0].name
        pick = st.selectbox(
            "Select run folder",
            list(run_options.keys()),
            index=list(run_options.keys()).index(default_name) if default_name in run_options else 0,
            key="select_run_folder",
        )
        _render_interactive_results(run_options[pick])
