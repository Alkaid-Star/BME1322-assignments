"""Reproduce Assignment 3 experiments from the repository root.

    python assignment3/main.py

Course inputs may be placed beside this file OR in the repository root.
No simulator constants, hidden state, reward tables, or RNG are read.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import statistics

from model_based import ModelBasedAgent
from q_learning import QLearningAgent

HERE = Path(__file__).resolve().parent
STATES = [f"B{i}" for i in range(1, 10)]
GAMMA = 0.9
MODEL_BUDGETS = [10, 20, 50, 100, 200, 500, 1000, 2000]


def load_environment(env_dir=None):
    candidates = [Path(env_dir)] if env_dir else [HERE.parent, HERE]
    for directory in candidates:
        source = directory / "glucose_env.py"
        if source.is_file():
            spec = importlib.util.spec_from_file_location("_course_glucose_env", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.GlucoseEnv, source
    raise FileNotFoundError("Place course glucose_env.py in the repository root or assignment3/")


def collect_data(env_class, n_episodes, seed):
    """Independent action RNG; only reset/step/actions of the env are used."""
    episodes = []
    for ep in range(n_episodes):
        env = env_class(seed=seed + ep)
        action_rng = random.Random(seed + 1_000_000 + ep)
        state = env.reset()
        trajectory = []
        done = False
        while not done:
            action = action_rng.choice(env.actions)
            next_state, reward, done, _ = env.step(action)
            trajectory.append((state, action, reward, next_state, done))
            state = next_state
        episodes.append(trajectory)
    return episodes


def evaluate(env_class, policy, episodes=500, seed_base=100_000):
    rows = []
    decision_counts = dict.fromkeys(STATES, 0)
    for ep in range(episodes):
        env = env_class(seed=seed_base + ep)
        state = env.reset()
        initial_state = state
        total, steps, target = 0.0, 0, 0
        done = False
        while not done:
            decision_counts[state] += 1
            state, reward, done, _ = env.step(policy(state))
            total += reward
            steps += 1
            target += state == "B3"
        rows.append({"episode": ep + 1, "env_seed": seed_base + ep,
                     "return": total, "steps": steps, "target_steps": target,
                     "b1_terminal": int(state == "B1"),
                     "initial_state": initial_state})
    returns = [r["return"] for r in rows]
    sd = statistics.stdev(returns) if len(returns) > 1 else 0.0
    total_steps = sum(r["steps"] for r in rows)
    metrics = {"episodes": episodes, "mean_return": statistics.mean(returns),
               "return_sd": sd, "return_se": sd / math.sqrt(episodes),
               "target_ratio": sum(r["target_steps"] for r in rows) / total_steps,
               "b1_rate": sum(r["b1_terminal"] for r in rows) / episodes,
               "b1_count": sum(r["b1_terminal"] for r in rows),
               "mean_steps": total_steps / episodes, "total_steps": total_steps,
               "initial_b1_count": sum(r["initial_state"] == "B1" for r in rows),
               "initial_b1_terminal_count": sum(r["initial_state"] == "B1" and r["b1_terminal"] for r in rows),
               "decision_counts": decision_counts}
    return metrics, rows


def train_online(env_class, actions, episodes, seed, mode, env_seed_base, action_seed_base):
    agent = QLearningAgent(STATES, actions, gamma=GAMMA, alpha=0.5, seed=action_seed_base + seed)
    rows = []
    for ep in range(episodes):
        env = env_class(seed=env_seed_base + seed * 100_000 + ep)
        state = env.reset()
        total, steps, target = 0.0, 0, 0
        epsilon = agent.epsilon
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total += reward
            steps += 1
            target += state == "B3"
        rows.append({"mode": mode, "seed": seed, "episode": ep + 1,
                     "epsilon": epsilon, "return": total, "steps": steps,
                     "target_steps": target, "b1_terminal": int(state == "B1")})
        if mode == "decay":
            agent.decay_epsilon()
    return agent, rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(result, online_rows, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 130,
                         "savefig.dpi": 170})
    actions = result["config"]["actions"]
    colors = ["#36699c", "#d68b25", "#479b77", "#b65e6d"]
    counts = result["model_based"]["2000"]["counts"]
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    x = np.arange(len(STATES))
    for j, action in enumerate(actions):
        values = [counts[s][action] for s in STATES]
        bars = ax.bar(x + (j - 1.5) * 0.2, values, width=0.19,
                      color=colors[j], label=action)
        ax.bar_label(bars, labels=[str(v) for v in values], padding=4, fontsize=8, rotation=90)
    ax.set(xticks=x, xticklabels=STATES, yscale="symlog", ylim=(0, 5000),
           ylabel="Visits (symlog scale; zeros shown)", xlabel="Observed state",
           title="Shared random-policy dataset: visits to all 36 state-action pairs")
    ax.legend(ncol=4, frameon=False)
    fig.savefig(figures / "visit_counts.png")
    plt.close(fig)

    labels = ["Model + VI", "Offline Q"]
    metrics = [result["model_based"]["2000"]["evaluation"], result["q_learning"]["evaluation"]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, key, title in zip(axes, ["mean_return", "target_ratio", "b1_rate"],
                              ["Undiscounted return", "Time in B3 (%)", "B1 termination (%)"]):
        values = [m[key] * (100 if key != "mean_return" else 1) for m in metrics]
        error = [1.96 * m["return_se"] for m in metrics] if key == "mean_return" else None
        bars = ax.bar(labels, values, color=[colors[0], colors[2]], yerr=error, capsize=4)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_title(title)
        if key != "mean_return":
            ax.set_ylim(0, max(values) * 1.25 + 1)
        else:
            ax.margins(y=0.25)
    fig.suptitle("500 held-out episodes per policy; return error bars = 1.96 SE")
    fig.savefig(figures / "offline_comparison.png")
    plt.close(fig)

    budgets = result["config"]["model_budgets"]
    positions = np.arange(len(budgets))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, key, title in zip(axes, ["mean_return", "target_ratio", "b1_rate"],
                              ["Undiscounted return", "Time in B3 (%)", "B1 termination (%)"]):
        items = [result["model_based"][str(n)]["evaluation"] for n in budgets]
        values = [m[key] * (100 if key != "mean_return" else 1) for m in items]
        errors = [1.96 * m["return_se"] for m in items] if key == "mean_return" else None
        ax.errorbar(positions, values, yerr=errors, marker="o", color=colors[0], capsize=4)
        ax.set(xticks=positions, xticklabels=budgets,
               xlabel="Training episodes (categorical spacing)", title=title)
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.margins(y=0.2)
        if key == "b1_rate":
            ax.set_ylim(0, max(1.0, max(values) * 1.2))
        elif key == "target_ratio":
            ax.set_ylim(0, 100)
    fig.suptitle("Model-based ablation: nested prefixes; return error bars = 1.96 SE")
    fig.savefig(figures / "data_ablation.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    window = 50
    for mode, label, color in [("fixed", "Fixed epsilon = 0.3", colors[1]),
                               ("decay", "Decaying epsilon (floor 0.05)", colors[0])]:
        group = [[r for r in online_rows if r["mode"] == mode and r["seed"] == seed]
                 for seed in result["config"]["online_seeds"]]
        for ax, key, scale, title in [(axes[0], "return", 1, "Training return"),
                                       (axes[1], "b1_terminal", 100, "B1 terminations (%)")]:
            smoothed = np.array([np.convolve([r[key] * scale for r in rows],
                                             np.ones(window) / window, mode="valid")
                                 for rows in group])
            mean, sd = smoothed.mean(axis=0), smoothed.std(axis=0, ddof=1)
            x = np.arange(window, window + len(mean))
            ax.plot(x, mean, color=color, label=label)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.16)
            ax.set(xlabel="Training episode", title=title)
        axes[2].plot([r["episode"] for r in group[0]], [r["epsilon"] for r in group[0]],
                     color=color, label=label)
    axes[2].legend(fontsize=8, loc="center right", frameon=False)
    axes[2].set(xlabel="Training episode", title="Exploration schedule", ylabel="Epsilon")
    fig.suptitle("Online Q-Learning: 5 seeds, trailing window 50; shading = +/- 1 seed SD")
    fig.savefig(figures / "online_learning.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    table = np.array([[result["q_learning"]["q_table"][s][a] for a in actions] for s in STATES])
    im = ax.imshow(table, cmap="RdYlBu", aspect="auto")
    for i in range(9):
        for j in range(4):
            ax.text(j, i, f"{table[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 1})
    ax.set(xticks=range(4), xticklabels=actions, yticks=range(9), yticklabels=STATES,
           title="Offline Q-Learning after one ordered pass (alpha = 0.5)", xlabel="Action")
    fig.colorbar(im, ax=ax, label="Q(s, a)")
    fig.savefig(figures / "q_table.png")
    plt.close(fig)
    return {"numpy": np.__version__, "matplotlib": matplotlib.__version__}


def run(args):
    env_class, env_path = load_environment(args.env_dir)
    actions = list(env_class(seed=0).actions)
    output = HERE / "results"
    figures = HERE / "figures"
    output.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    eval_seed = args.train_seed + 1_000_000
    online_env_seed = args.train_seed + 2_000_000
    online_action_seed = args.train_seed + 3_000_000
    data = collect_data(env_class, 2000, args.train_seed)
    fingerprint = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
    result = {"config": {"train_episodes": 2000, "train_seed": args.train_seed,
                          "model_budgets": MODEL_BUDGETS,
                          "train_action_seed_offset": 1_000_000,
                          "eval_episodes": 500, "eval_seed_base": eval_seed,
                          "online_episodes": args.online_episodes,
                          "online_seeds": [0, 1, 2, 3, 4],
                          "online_env_seed_base": online_env_seed,
                          "online_env_seed_stride": 100_000,
                          "online_action_seed_base": online_action_seed,
                          "actions": actions, "gamma": GAMMA, "alpha": 0.5,
                          "epsilon": 0.3, "epsilon_decay": 0.995, "epsilon_min": 0.05,
                          "python": platform.python_version(),
                          "env_sha256": hashlib.sha256(env_path.read_bytes()).hexdigest(),
                          "data_sha256": fingerprint,
                          "transitions": sum(map(len, data)),
                          "initial_b1_train": sum(ep[0][0] == "B1" for ep in data)},
              "model_based": {}, "q_learning": {}, "online": {}, "offline_repeats": []}
    for budget in MODEL_BUDGETS:
        agent = ModelBasedAgent(STATES, actions, gamma=GAMMA)
        agent.learn_model(data[:budget])
        agent.run_value_iteration()
        evaluation, rows = evaluate(env_class, agent.get_policy, seed_base=eval_seed)
        result["model_based"][str(budget)] = {
            "counts": agent.visit_counts,
            "values": {s: agent.get_value(s) for s in STATES},
            "policy": {s: agent.get_policy(s) for s in STATES},
            "action_values": {s: {a: agent.get_action_value(s, a) for a in actions} for s in STATES},
            "transition": {s: {a: agent.get_transition(s, a) for a in actions} for s in STATES},
            "reward": {s: {a: agent.get_reward(s, a) for a in actions} for s in STATES},
            "iterations": agent.iterations, "last_delta": agent.last_delta,
            "transitions": sum(map(len, data[:budget])), "evaluation": evaluation}
        write_csv(output / f"evaluation_model_{budget}.csv", rows)
        print(f"Model/VI {budget}: {evaluation}", flush=True)
    q = QLearningAgent(STATES, actions, gamma=GAMMA, alpha=0.5)
    q.learn(data)
    evaluation, rows = evaluate(env_class, q.get_policy, seed_base=eval_seed)
    result["q_learning"] = {"q_table": q.q,
                             "policy": {s: q.get_policy(s) for s in STATES},
                             "evaluation": evaluation}
    write_csv(output / "evaluation_offline_q.csv", rows)
    print(f"Offline Q: {evaluation}", flush=True)
    # The main policies can coincide. Independent, predetermined repeats expose
    # training-data variability and provide truthful examples for analysis Q2.
    result["config"]["repeat_train_seeds"] = [args.train_seed + offset for offset in [10_000, 20_000, 30_000, 40_000, 50_000]]
    for repeat_seed in result["config"]["repeat_train_seeds"]:
        repeat_data = collect_data(env_class, 2000, repeat_seed)
        model = ModelBasedAgent(STATES, actions, gamma=GAMMA)
        model.learn_model(repeat_data)
        model.run_value_iteration()
        direct = QLearningAgent(STATES, actions, gamma=GAMMA, alpha=0.5)
        direct.learn(repeat_data)
        item = {"train_seed": repeat_seed, "transitions": sum(map(len, repeat_data)),
                "data_sha256": hashlib.sha256(json.dumps(repeat_data, separators=(",", ":")).encode()).hexdigest(),
                "model_policy": {s: model.get_policy(s) for s in STATES},
                "q_policy": {s: direct.get_policy(s) for s in STATES},
                "counts": model.visit_counts,
                "model_action_values": {s: {a: model.get_action_value(s, a) for a in actions} for s in STATES},
                "q_table": direct.q}
        for name, policy in [("model", model.get_policy), ("q", direct.get_policy)]:
            metrics, repeat_rows = evaluate(env_class, policy, seed_base=eval_seed)
            item[f"{name}_evaluation"] = metrics
            write_csv(output / f"evaluation_repeat_{repeat_seed}_{name}.csv", repeat_rows)
        result["offline_repeats"].append(item)
        mismatches = [s for s in STATES[1:] if item["model_policy"][s] != item["q_policy"][s]]
        print(f"Independent offline repeat seed={repeat_seed}: differences={mismatches}", flush=True)
    online_rows = []
    for mode in ["fixed", "decay"]:
        result["online"][mode] = []
        for seed in result["config"]["online_seeds"]:
            agent, rows = train_online(env_class, actions, args.online_episodes, seed, mode,
                                       env_seed_base=online_env_seed, action_seed_base=online_action_seed)
            online_rows.extend(rows)
            final_evaluation, eval_rows = evaluate(env_class, agent.get_policy, seed_base=eval_seed)
            write_csv(output / f"evaluation_online_{mode}_{seed}.csv", eval_rows)
            tail = rows[-500:]
            item = {"seed": seed, "total_steps": sum(r["steps"] for r in rows),
                    "tail_mean_return": statistics.mean(r["return"] for r in tail),
                    "tail_b1_rate": statistics.mean(r["b1_terminal"] for r in tail),
                    "cumulative_return": sum(r["return"] for r in rows),
                    "final_epsilon": agent.epsilon, "evaluation": final_evaluation,
                    "policy": {s: agent.get_policy(s) for s in STATES}}
            result["online"][mode].append(item)
            print(f"Online {mode}, seed={seed}: tail return={item['tail_mean_return']:.3f}, "
                  f"greedy return={final_evaluation['mean_return']:.3f}", flush=True)
    write_csv(output / "online_training.csv", online_rows)
    count_rows = [{"state": s, "action": a, "visits": result["model_based"]["2000"]["counts"][s][a]}
                  for s in STATES for a in actions]
    write_csv(output / "visit_counts.csv", count_rows)
    versions = make_figures(result, online_rows, figures)
    result["config"].update(versions)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    from audit_experiments import run_audit
    audit_summary = run_audit(env_class=env_class, main_seed=args.train_seed, expected_summary=result)
    from report_builder import write_reports
    write_reports(result, HERE, audit_summary=audit_summary)
    print("Finished: assignment3/report.md, analysis.md, figures/, results/", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-dir", help="Directory containing the unmodified course glucose_env.py")
    parser.add_argument("--train-seed", type=int, default=20261108,
                        help="Master seed; evaluation/online/repeat seeds are derived with disjoint offsets")
    parser.add_argument("--online-episodes", type=int, default=2000)
    arguments = parser.parse_args()
    if arguments.online_episodes < 500:
        parser.error("--online-episodes must be at least 500 (window/tail statistics)")
    run(arguments)
