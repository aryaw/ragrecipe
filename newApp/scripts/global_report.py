import json
import pandas as pd
import plotly.express as px
from pathlib import Path
import ast

LOG_DIR = Path("logs")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(exist_ok=True)


def _parse_line(line: str):
    try:
        if "{" not in line:
            return None
        raw = line.split("|")[-1].strip()

        try:
            return json.loads(raw)
        except Exception:
            return ast.literal_eval(raw)
    except Exception:
        return None


def load_logs():
    rows = []

    if not LOG_DIR.exists():
        return pd.DataFrame()

    for file in LOG_DIR.glob("*.log"):
        try:
            with open(file) as f:
                for line in f:
                    data = _parse_line(line)
                    if isinstance(data, dict):
                        rows.append(data)
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).reset_index(drop=True)

    numeric_cols = [
        "latency_sec",
        "total_time_sec",
        "retrieve_time_sec",
        "rank_time_sec",
        "time_sec",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "prompt_tokens_est",
        "completion_tokens_est",
        "total_tokens_est",
        "final_results",
        "num_candidates",
        "num_results_before_filter",
        "num_results_after_filter",
        "top10_overlap",
        "avg_position_shift",
        "tokens_per_sec",
        "input_results",
        "after_llm_filter",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["idx"] = df.index

    return df


def build_report(df: pd.DataFrame):
    figs = []

    if df.empty:
        return figs

    if "latency_sec" in df.columns:
        figs.append(px.line(df, x="idx", y="latency_sec", title="Latency Over Time"))

    if "total_time_sec" in df.columns:
        figs.append(px.line(df, x="idx", y="total_time_sec", title="Pipeline Total Time"))

    if "time_sec" in df.columns:
        figs.append(px.line(df, x="idx", y="time_sec", title="Service Time"))

    if "retrieve_time_sec" in df.columns and "rank_time_sec" in df.columns:
        figs.append(px.line(
            df,
            x="idx",
            y=["retrieve_time_sec", "rank_time_sec"],
            title="Retrieve vs Rank Time"
        ))

    if "final_results" in df.columns:
        figs.append(px.line(df, x="idx", y="final_results", title="Final Results Trend"))

    if "num_candidates" in df.columns:
        figs.append(px.line(df, x="idx", y="num_candidates", title="Candidates Trend"))

    if "num_results_before_filter" in df.columns and "num_results_after_filter" in df.columns:
        figs.append(px.line(
            df,
            x="idx",
            y=["num_results_before_filter", "num_results_after_filter"],
            title="Before vs After Filter"
        ))

    if "input_results" in df.columns and "after_llm_filter" in df.columns:
        figs.append(px.line(
            df,
            x="idx",
            y=["input_results", "after_llm_filter"],
            title="LLM Filter Effect"
        ))

    if "total_tokens_est" in df.columns:
        figs.append(px.line(df, x="idx", y="total_tokens_est", title="Local Tokens Over Time"))

    if "tokens_per_sec" in df.columns:
        figs.append(px.line(df, x="idx", y="tokens_per_sec", title="Tokens Per Second (TPS)"))

    if "top10_overlap" in df.columns:
        figs.append(px.line(df, x="idx", y="top10_overlap", title="Ranking Overlap Trend"))

    if "avg_position_shift" in df.columns:
        figs.append(px.line(df, x="idx", y="avg_position_shift", title="Ranking Shift Trend"))

    if "latency_sec" in df.columns and "tokens_per_sec" in df.columns:
        figs.append(px.line(
            df,
            x="idx",
            y=["latency_sec", "tokens_per_sec"],
            title="Latency vs TPS"
        ))

    summary = {}

    def _mean(col):
        return df[col].dropna().mean() if col in df.columns else None

    summary["pipeline_sec"] = _mean("total_time_sec")
    summary["service_sec"] = _mean("time_sec")
    summary["api_sec"] = _mean("latency_sec")
    summary["tps"] = _mean("tokens_per_sec")
    summary["prompt_tokens"] = _mean("prompt_tokens_est")
    summary["completion_tokens"] = _mean("completion_tokens_est")
    summary["rank_time"] = _mean("rank_time_sec")
    summary["retrieve_time"] = _mean("retrieve_time_sec")
    summary["llm_filter_drop"] = (
        _mean("input_results") - _mean("after_llm_filter")
        if "input_results" in df.columns and "after_llm_filter" in df.columns
        else None
    )

    summary = {k: v for k, v in summary.items() if v is not None}

    if summary:
        summary_df = pd.DataFrame({
            "metric": list(summary.keys()),
            "value": list(summary.values())
        })

        figs.append(px.bar(
            summary_df,
            x="metric",
            y="value",
            title="System Summary"
        ))

    return figs


def save_html(figs):
    if not figs:
        print("No figures generated")
        return

    html = "<html><body>"

    for fig in figs:
        html += fig.to_html(full_html=False, include_plotlyjs="cdn")

    html += "</body></html>"

    out = OUT_DIR / "full_report.html"
    with open(out, "w") as f:
        f.write(html)

    print(f"Report saved: {out}")


def main():
    df = load_logs()

    if df.empty:
        print("No data")
        return

    df.to_csv(OUT_DIR / "metrics.csv", index=False)

    figs = build_report(df)
    save_html(figs)


if __name__ == "__main__":
    main()