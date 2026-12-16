import pandas as pd
import numpy as np
import copy
import matplotlib.pyplot as plt
from titanic_ml.common.experiments.hpo import run_hyperparameter_search
from titanic_ml.common.experiments.report import summarize_threshold_candidates
from titanic_ml.common.experiments.threshold import run_threshold_experiment

from titanic_ml.common.experiments.save_load import (
    save_results,
    save_threshold_results,
    save_configs,
    load_results,
)

def hpo_best_by_group(
    results,
    group_by,
    decimals=5,
):
    if isinstance(group_by, str):
        group_by = [group_by]

    best = (
        results.sort_values(
            [
                "mean_test_accuracy",
                "mean_test_f1",
                "std_test_accuracy",
            ],
            ascending=[False, False, True],
        )
        .drop_duplicates(subset=group_by)
    )

    param_columns = [
        col for col in results.columns
        if col.startswith("param_")
        and col not in group_by
    ]

    metric_columns = [
        "mean_test_accuracy",
        "std_test_accuracy",
        "mean_test_precision",
        "mean_test_recall",
        "mean_test_f1",
        "mean_train_accuracy",
    ]

    columns = [
        *group_by,
        *param_columns,
        *metric_columns,
    ]

    columns = [
        col for col in columns
        if col in best.columns
    ]

    return (
        best[columns]
        .round(decimals)
        .reset_index(drop=True)
    )

def class_weight_sort_key(weight):
    if weight is None:
        return 1.0

    if isinstance(weight, dict):
        return weight.get(1, 1.0) / weight.get(0, 1.0)

    if weight == "balanced":
        return np.inf

    raise ValueError(f"Unsupported class weight: {weight}")

def sort_by_class_weight(
    results,
    column="class_weight",
):
    return (
        results
        .sort_values(
            by=column,
            key=lambda values: values.map(
                class_weight_sort_key
            ),
            kind="stable",
        )
        .reset_index(drop=True)
    )

def compare_threshold_experiments(
    results,
    threshold_configs,
    experiment_configs_by_name,
    decimals=5,
    metrics=None,
    model_params=None,
):
    if metrics is None:
        metrics = ["accuracy", "precision", "recall", "f1"]

    if model_params is None:
        model_params = ["class_weight"]

    rows = []

    for threshold_name, group in results.groupby(
        "threshold_experiment",
        sort=False,
    ):
        threshold_config = threshold_configs[threshold_name]

        source_config = experiment_configs_by_name[
            threshold_config["source_experiment"]
        ]

        default = group[group["method"] == "default"]
        tuned = group[group["method"] == "tuned"]

        selected_thresholds = tuned["threshold"]

        row = {
            "experiment": threshold_name,
        }

        for param in model_params:
            row[param] = source_config["model_params"].get(param)

        for metric in metrics:
            default_mean = default[metric].mean()
            tuned_mean = tuned[metric].mean()

            row.update({
                f"default_{metric}": default_mean,
                f"tuned_{metric}": tuned_mean,
                f"{metric}_delta": tuned_mean - default_mean,
            })

        row.update({
            "mean_threshold": selected_thresholds.mean(),
            "threshold_std": selected_thresholds.std(ddof=0),
            "min_threshold": selected_thresholds.min(),
            "max_threshold": selected_thresholds.max(),
            "threshold_counts": (
                selected_thresholds
                .value_counts()
                .sort_index()
                .to_dict()
            ),
        })

        rows.append(row)

    comparison = pd.DataFrame(rows)

    if comparison.empty:
        return comparison

    sort_columns = [
        f"tuned_{metric}"
        for metric in metrics
    ]

    comparison = comparison.sort_values(
        sort_columns,
        ascending=False,
        kind="stable",
    )

    if decimals is not None:
        comparison = comparison.round(decimals)

    return comparison.reset_index(drop=True)

def prepare_hpo_exploration(results):
    prepared = results.copy()

    param_columns = [
        col for col in prepared.columns
        if col.startswith("param_")
    ]

    for col in param_columns:
        prepared[col] = prepared[col].map(
            normalize_hpo_param
        )

    return prepared


def normalize_hpo_param(value):
    if value is None:
        return "None"

    if isinstance(value, dict):
        return repr(dict(sorted(value.items())))

    if isinstance(value, (list, set, np.ndarray)):
        return repr(value)

    return value

def hpo_metric_grid(
    results,
    metric="mean_test_accuracy",
    column_param=None,
    decimals=5,
):
    varying_params = list(get_varying_params(results))

    if not varying_params:
        return results[[metric]].round(decimals)

    if len(varying_params) == 1:
        return (
            results
            .set_index(varying_params[0])[[metric]]
            .sort_index()
            .round(decimals)
        )

    if column_param is None:
        column_param = varying_params[0]

    if column_param not in varying_params:
        raise ValueError(
            f"{column_param} is not a varying parameter."
        )

    index_params = [
        param for param in varying_params
        if param != column_param
    ]

    grid = results.pivot(
        index=index_params,
        columns=column_param,
        values=metric,
    )

    return grid.round(decimals)

def find_pareto_frontier(
    results,
    maximize=None,
    minimize=None,
    column_name="is_pareto_optimal",
):
    maximize = list(maximize or [])
    minimize = list(minimize or [])

    objectives = maximize + minimize

    if not objectives:
        raise ValueError(
            "At least one objective must be specified."
        )

    if len(objectives) != len(set(objectives)):
        raise ValueError(
            "Objective columns must be unique."
        )

    missing_columns = (
        set(objectives) - set(results.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing objective columns: "
            f"{sorted(missing_columns)}"
        )

    values = results[objectives].to_numpy(
        dtype=float,
        copy=True,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Objective values must be finite."
        )

    # Convert minimization objectives into
    # equivalent maximization objectives.
    values[:, len(maximize):] *= -1

    is_pareto_optimal = np.ones(
        len(values),
        dtype=bool,
    )

    for i, candidate in enumerate(values):
        at_least_as_good = np.all(
            values >= candidate,
            axis=1,
        )

        strictly_better = np.any(
            values > candidate,
            axis=1,
        )

        dominates_candidate = (
            at_least_as_good & strictly_better
        )

        is_pareto_optimal[i] = (
            not dominates_candidate.any()
        )

    annotated = results.copy()
    annotated[column_name] = is_pareto_optimal

    return annotated

def summarize_threshold_experiments(
    results,
    threshold_configs,
    experiment_configs_by_name,
    model_params=None,
    decimals=5,
):
    model_params = model_params or []

    summaries = []

    for threshold_name, group in results.groupby(
        "threshold_experiment",
        sort=False,
    ):
        threshold_config = threshold_configs[
            threshold_name
        ]

        source_config = experiment_configs_by_name[
            threshold_config["source_experiment"]
        ]

        summary = summarize_threshold_candidates(
            group,
            decimals=None,
        )

        summary["threshold_experiment"] = threshold_name

        for param in model_params:
            value = source_config["model_params"].get(
                param
            )

            summary[param] = [value] * len(summary)

        summaries.append(summary)

    if not summaries:
        return pd.DataFrame()

    combined = pd.concat(
        summaries,
        ignore_index=True,
    )

    metadata_columns = [
        "threshold_experiment",
        *model_params,
    ]

    metric_columns = [
        col for col in combined.columns
        if col not in metadata_columns
    ]

    combined = combined[
        metadata_columns + metric_columns
    ]

    if decimals is not None:
        combined = combined.round(decimals)

    return combined

def plot_pareto_frontier(
    results,
    x,
    y,
    pareto_column="is_pareto_optimal",
    group_by=None,
    figsize=(10, 6),
    connect_frontier=False,
    ax=None,
    show_dominated=True,
):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    if group_by is None:
        groups = [("Candidates", results)]
    else:
        groups = results.groupby(
            group_by,
            sort=False,
            dropna=False,
        )

    for name, group in groups:
        dominated = group[~group[pareto_column]]
        frontier = group[group[pareto_column]]

        points = ax.scatter(
            dominated[x] if show_dominated else [],
            dominated[y] if show_dominated else [],
            alpha=0.20,
            s=20,
        )

        color = points.get_facecolor()[0]

        ax.scatter(
            frontier[x],
            frontier[y],
            color=color,
            edgecolors="black",
            linewidths=0.6,
            s=45,
            label=str(name),
        )

    if connect_frontier:
        frontier = (
            results[results[pareto_column]]
            .sort_values(x)
        )

        ax.plot(
            frontier[x],
            frontier[y],
            color="black",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
        )

    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Pareto frontier: {x} vs {y}")

    ax.grid(alpha=0.2)

    if group_by is not None:
        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )

    return ax

def find_threshold_operating_points(
    candidates,
    constraints=None,
    optimize="recall_mean",
    tie_breakers=None,
    top_n=None,
):
    constraints = constraints or {}
    tie_breakers = tie_breakers or []

    if top_n is not None and top_n < 1:
        raise ValueError("top_n must be positive or None.")

    sort_columns = list(
        dict.fromkeys([optimize, *tie_breakers])
    )

    required_columns = set(constraints) | set(sort_columns)
    missing_columns = required_columns - set(candidates.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    eligible = candidates.dropna(
        subset=list(required_columns)
    )

    for metric, minimum in constraints.items():
        eligible = eligible[eligible[metric] >= minimum]

    eligible = eligible.sort_values(
        by=sort_columns,
        ascending=False,
        kind="stable",
    )

    eligible_count = len(eligible)

    if top_n is not None:
        eligible = eligible.head(top_n)

    success = eligible_count > 0

    return {
        "status": (
            "success"
            if success
            else "no_eligible_candidate"
        ),
        "message": (
            "Eligible operating points found."
            if success
            else "No candidate satisfies the requirements."
        ),
        "total_candidates": len(candidates),
        "eligible_candidates": eligible_count,
        "returned_candidates": len(eligible),
        "constraints": constraints.copy(),
        "optimize": optimize,
        "operating_points": eligible.reset_index(drop=True),
    }

def compare_threshold_operating_points(
    results,
    threshold_configs,
    experiment_configs_by_name,
    constraints=None,
    optimize="recall_mean",
    tie_breakers=None,
    model_params=None,
    decimals=5,
):
    model_params = model_params or []
    tie_breakers = tie_breakers or []

    rows = []

    for threshold_name, group in results.groupby(
        "threshold_experiment",
        sort=False,
    ):
        threshold_config = threshold_configs[threshold_name]

        source_config = experiment_configs_by_name[
            threshold_config["source_experiment"]
        ]

        candidates = summarize_threshold_candidates(
            group,
            decimals=None,
        )

        selection = find_threshold_operating_points(
            candidates=candidates,
            constraints=constraints,
            optimize=optimize,
            tie_breakers=tie_breakers,
            top_n=1,
        )

        operating_points = selection["operating_points"]

        best = (
            operating_points.iloc[0].to_dict()
            if not operating_points.empty
            else {}
        )

        row = {
            "experiment": threshold_name,
        }

        for param in model_params:
            row[param] = source_config["model_params"].get(param)

        row.update({
                "status": selection["status"],
                "message": selection["message"],
                "total_candidates": selection["total_candidates"],
                "eligible_candidates": selection["eligible_candidates"],
            })

        for col in candidates.columns:
            row[col] = best.get(col, np.nan)

        rows.append(row)

    comparison = pd.DataFrame(rows)

    if comparison.empty:
        return comparison

    sort_columns = list(
        dict.fromkeys([optimize, *tie_breakers])
    )

    comparison = comparison.sort_values(
        by=sort_columns,
        ascending=False,
        na_position="last",
        kind="stable",
    )

    if decimals is not None:
        comparison = comparison.round(decimals)

    return comparison.reset_index(drop=True)

def get_varying_params(results):
    varying_params = {}

    for col in results.columns:
        if not col.startswith("param_"):
            continue

        values = results[col].dropna().unique().tolist()

        if len(values) > 1:
            varying_params[col] = values

    return varying_params

def get_optimization_type(exp_configs):
    if not exp_configs:
        raise ValueError(
            "No experiment configurations provided."
        )

    experiment_types = set()

    for exp_name, exp in exp_configs.items():
        if exp.get("threshold_experiment"):
            experiment_types.add("threshold")

        elif exp.get("hyperparameter_search"):
            experiment_types.add("hpo")

        else:
            raise ValueError(
                f"Experiment '{exp_name}' is neither "
                "an HPO nor a threshold experiment."
            )

    if len(experiment_types) != 1:
        raise ValueError(
            "Cannot mix HPO and threshold experiments "
            "in the same optimization group."
        )

    return experiment_types.pop()

def execute_hpo_experiments(
    df,
    exp_configs,
    target="Survived",
    context_df=None,
):
    searches, results = run_hyperparameter_search(
        df=df,
        experiments=exp_configs,
        target=target,
        context_df=context_df,
    )

    return {
        "experiment_type": "hpo",
        "experiment_configs": copy.deepcopy(exp_configs),
        "results": results,
        "searches": searches,
    }

def execute_threshold_experiments(
    df,
    exp_configs,
    threshold_configs,
    experiment_configs_by_name,
    target="Survived",
    context_df=None,
):
    outer_results_list = []
    inner_candidates_list = []
    used_threshold_configs = {}

    # Resolve and validate configurations before execution.
    for exp_name, exp in exp_configs.items():
        threshold_name = exp["threshold_experiment"]

        if threshold_name in used_threshold_configs:
            raise ValueError(
                f"Duplicate threshold experiment: "
                f"'{threshold_name}'."
            )

        threshold_config = threshold_configs[
            threshold_name
        ]

        source_name = threshold_config[
            "source_experiment"
        ]

        if source_name not in experiment_configs_by_name:
            raise ValueError(
                f"Source experiment '{source_name}' "
                "was not found."
            )

        used_threshold_configs[threshold_name] = (
            threshold_config
        )

    # Execute the validated threshold experiments.
    for threshold_config in used_threshold_configs.values():

        outer_results, inner_candidates = (
            run_threshold_experiment(
                df=df,
                threshold_config=threshold_config,
                experiment_configs_by_name=(
                    experiment_configs_by_name
                ),
                target=target,
                context_df=context_df,
            )
        )

        outer_results_list.append(outer_results)
        inner_candidates_list.append(inner_candidates)

    return {
        "experiment_type": "threshold",
        "experiment_configs": copy.deepcopy(exp_configs),
        "threshold_configs": copy.deepcopy(used_threshold_configs),
        "outer_results": pd.concat(
            outer_results_list,
            ignore_index=True,
        ),
        "inner_candidates": pd.concat(
            inner_candidates_list,
            ignore_index=True,
        ),
    }

def execute_optimization(
    df,
    exp_configs,
    target="Survived",
    context_df=None,
    threshold_configs=None,
    experiment_configs_by_name=None,
):
    experiment_type = get_optimization_type(
        exp_configs
    )

    if experiment_type == "hpo":
        return execute_hpo_experiments(
            df=df,
            exp_configs=exp_configs,
            target=target,
            context_df=context_df,
        )

    if experiment_type == "threshold":

        if threshold_configs is None:
            raise ValueError(
                "Threshold configurations are required "
                "for threshold optimization."
            )

        if experiment_configs_by_name is None:
            raise ValueError(
                "Source experiment configurations are "
                "required for threshold optimization."
            )

        return execute_threshold_experiments(
            df=df,
            exp_configs=exp_configs,
            threshold_configs=threshold_configs,
            experiment_configs_by_name=(
                experiment_configs_by_name
            ),
            target=target,
            context_df=context_df,
        )

    raise ValueError(
        f"Unsupported optimization type: "
        f"'{experiment_type}'."
    )

def save_optimization_results(
    execution,
    paths,
    append=True,
):
    experiment_type = execution["experiment_type"]

    if experiment_type == "hpo":

        save_results(
            results_df=execution["results"],
            path=paths["hpo_results"],
            append=append,
        )

        save_configs(
            configs=execution["experiment_configs"],
            path=paths["hpo_configs"],
            append=append,
        )

    elif experiment_type == "threshold":

        save_threshold_results(
            results_df=execution["outer_results"],
            path=paths["threshold_outer_results"],
            append=append,
        )

        save_threshold_results(
            results_df=execution["inner_candidates"],
            path=paths["threshold_inner_candidates"],
            append=append,
        )

        save_configs(
            configs=execution["threshold_configs"],
            path=paths["threshold_configs"],
            append=append,
        )

    else:
        raise ValueError(
            f"Unsupported optimization type: "
            f"'{experiment_type}'."
        )

def filter_experiment_results(
    results,
    experiment_names,
    column="experiment",
):
    experiment_names = set(experiment_names)

    if not experiment_names:
        raise ValueError(
            "No experiment names provided."
        )

    if column not in results.columns:
        raise ValueError(
            f"Missing experiment column: '{column}'."
        )

    available_names = set(
        results[column].dropna().unique()
    )

    missing_names = (
        experiment_names - available_names
    )

    if missing_names:
        raise ValueError(
            "Missing results for experiments: "
            f"{sorted(missing_names)}"
        )

    filtered = results[
        results[column].isin(experiment_names)
    ]

    return filtered.copy().reset_index(drop=True)

def load_optimization_results(
    exp_configs,
    paths,
    threshold_configs=None,
):
    experiment_type = get_optimization_type(
        exp_configs
    )

    if experiment_type == "hpo":

        experiment_names = [
            exp["name"]
            for exp in exp_configs.values()
        ]

        results = load_results(
            path=paths["hpo_results"]
        )

        results = filter_experiment_results(
            results=results,
            experiment_names=experiment_names,
            column="source_search",
        )

        return {
            "experiment_type": "hpo",
            "experiment_configs": copy.deepcopy(exp_configs),
            "results": results,
            "searches": {},
        }

    elif experiment_type == "threshold":

        if threshold_configs is None:
            raise ValueError(
                "Threshold configurations are required "
                "for threshold optimization."
            )

        threshold_names = [
            exp["threshold_experiment"]
            for exp in exp_configs.values()
        ]

        used_threshold_configs = {
            name: threshold_configs[name]
            for name in threshold_names
        }

        outer_results = filter_experiment_results(
            results=load_results(
                path=paths["threshold_outer_results"]
            ),
            experiment_names=threshold_names,
            column="threshold_experiment",
        )

        inner_candidates = filter_experiment_results(
            results=load_results(
                path=paths["threshold_inner_candidates"]
            ),
            experiment_names=threshold_names,
            column="threshold_experiment",
        )

        return {
            "experiment_type": "threshold",
            "experiment_configs": copy.deepcopy(exp_configs),
            "threshold_configs": copy.deepcopy(
                used_threshold_configs
            ),
            "outer_results": outer_results,
            "inner_candidates": inner_candidates,
        }

    raise ValueError(
        f"Unsupported optimization type: "
        f"'{experiment_type}'."
    )

