"""Independent audit of estimates, Bellman updates, evaluation, and data budgets.

Run from the repository root: python assignment3/audit_experiments.py
Uses only experience and the simulator's reset/step/actions API.
"""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

from model_based import ModelBasedAgent
from q_learning import QLearningAgent

HERE = Path(__file__).resolve().parent
BUDGETS = [10, 20, 25, 50, 100, 200, 500, 1000, 2000]


def reference_estimates(episodes, states, actions):
    """Independent arrays built from raw tuples, never from agent tables."""
    si = {s: i for i, s in enumerate(states)}
    ai = {a: i for i, a in enumerate(actions)}
    counts = np.zeros((len(states), len(actions), len(states)), dtype=np.int64)
    sums = np.zeros((len(states), len(actions)))
    indexed = []
    for episode in episodes:
        for state, action, reward, next_state, done in episode:
            i, j, k = si[state], ai[action], si[next_state]
            counts[i, j, k] += 1
            sums[i, j] += reward
            indexed.append((i, j, reward, k, done))
    visits = counts.sum(axis=2)
    denominator = np.maximum(visits, 1)
    probabilities = counts / denominator[:, :, None]
    probabilities[visits == 0] = 1.0 / len(states)
    rewards = sums / denominator
    return probabilities, rewards, indexed


def reference_model(probabilities, rewards, states, gamma=0.9):
    values = np.zeros(len(states))
    terminal = states.index("B1")
    for iteration in range(1, 1001):
        continuation = values.copy()
        continuation[terminal] = 0
        q_values = rewards + gamma * (probabilities @ continuation)
        updated = q_values.max(axis=1)
        updated[terminal] = 0
        delta = float(np.max(np.abs(updated - values)))
        values = updated
        if delta < 1e-4:
            break
    q_values = rewards + gamma * (probabilities @ values)
    policy = q_values.argmax(axis=1)
    # A different method checks the approximate VI fixed point: solve the
    # learned greedy policy's linear equations, then verify it stays greedy.
    p_policy = probabilities[np.arange(len(states)), policy].copy()
    r_policy = rewards[np.arange(len(states)), policy].copy()
    p_policy[:, terminal] = 0
    p_policy[terminal, :] = 0
    r_policy[terminal] = 0
    exact_value = np.linalg.solve(np.eye(len(states)) - gamma * p_policy, r_policy)
    exact_q = rewards + gamma * (probabilities @ exact_value)
    assert np.array_equal(policy, exact_q.argmax(axis=1))
    residual = exact_q.max(axis=1) - exact_value
    residual[terminal] = 0
    return values, q_values, policy, {
        "iterations": iteration,
        "linear_solve_bellman_residual": float(np.max(np.abs(residual))),
        "vi_vs_exact_policy_value_max_abs": float(np.max(np.abs(exact_value - values)))}


def reference_q(indexed, n_states, n_actions):
    # TD-error form with independent arrays, compared at EVERY transition.
    values = np.zeros((n_states, n_actions))
    for i, j, reward, k, done in indexed:
        target = reward if done else reward + 0.9 * values[k].max()
        values[i, j] += 0.5 * (target - values[i, j])
        yield i, j, values[i, j]


def independent_evaluate(env_class, policy, states, seed_base=100_000, n=500):
    """A second evaluator, also tracking actual decision-state visits."""
    decision_counts = dict.fromkeys(states, 0)
    rows = []
    trace = hashlib.sha256()
    for episode in range(n):
        env = env_class(seed=seed_base + episode)
        observation = env.reset()
        initial = observation
        rewards, next_observations = [], []
        done = False
        while not done:
            action = policy[observation]
            decision_counts[observation] += 1
            following, reward, done, _ = env.step(action)
            trace.update(repr((observation, action, reward, following, done)).encode())
            rewards.append(reward)
            next_observations.append(following)
            observation = following
        rows.append({"episode": episode + 1, "env_seed": seed_base + episode,
                     "return": sum(rewards), "steps": len(rewards),
                     "target_steps": next_observations.count("B3"),
                     "b1_terminal": int(observation == "B1"), "initial_state": initial})
    total_steps = sum(row["steps"] for row in rows)
    metrics = {"mean_return": statistics.mean(row["return"] for row in rows),
               "target_ratio": sum(row["target_steps"] for row in rows) / total_steps,
               "b1_rate": sum(row["b1_terminal"] for row in rows) / n,
               "mean_steps": total_steps / n,
               "decision_counts": decision_counts, "trace_sha256": trace.hexdigest()}
    return metrics, rows


def check_saved_rows(path, rows):
    with path.open(encoding="utf-8", newline="") as stream:
        stored = list(csv.DictReader(stream))
    assert len(stored) == len(rows)
    for saved, actual in zip(stored, rows):
        for key, value in actual.items():
            if isinstance(value, str):
                assert saved[key] == value
            else:
                assert math.isclose(float(saved[key]), value, abs_tol=1e-12, rel_tol=1e-12)


def run_audit(env_class=None, main_seed=None, expected_summary=None):
    from main import collect_data, load_environment, STATES, write_csv
    if env_class is None:
        env_class, _ = load_environment()
    actions = list(env_class(seed=0).actions)
    states = STATES
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    if expected_summary is None:
        expected_summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    config = expected_summary["config"]
    if main_seed is None:
        main_seed = config["train_seed"]
    if config["train_seed"] != main_seed:
        raise ValueError("Use the same main training seed as results/summary.json")
    seeds = list(dict.fromkeys([main_seed] + config["repeat_train_seeds"]))
    eval_seed = config["eval_seed_base"]
    records = []
    verification_budgets = sorted(map(int, expected_summary["model_based"]))
    reference_checks = []
    main_traces = {}
    main_models = {}
    main_non_b1_done = None
    for seed in seeds:
        data = collect_data(env_class, 2000, seed)
        data_hash = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
        if seed == main_seed:
            assert data_hash == expected_summary["config"]["data_sha256"]
            main_non_b1_done = sum(t[4] and t[3] != "B1" for ep in data for t in ep)
        full_model = ModelBasedAgent(states, actions)
        full_model.learn_model(data)
        full_model.run_value_iteration()
        full_policy = {s: full_model.get_policy(s) for s in states}
        for budget in BUDGETS:
            subset = data[:budget]
            model = ModelBasedAgent(states, actions)
            model.learn_model(subset)
            model.run_value_iteration()
            direct = QLearningAgent(states, actions)
            direct.learn(subset)
            p_ref, r_ref, indexed = reference_estimates(subset, states, actions)
            v_ref, q_ref, pi_ref, linear = reference_model(p_ref, r_ref, states)
            p_actual = np.array([[[model.get_transition(s, a)[ns] for ns in states]
                                  for a in actions] for s in states])
            r_actual = np.array([[model.get_reward(s, a) for a in actions] for s in states])
            v_actual = np.array([model.get_value(s) for s in states])
            assert np.max(np.abs(p_actual - p_ref)) < 1e-12
            assert np.max(np.abs(r_actual - r_ref)) < 1e-12
            assert np.max(np.abs(v_actual - v_ref)) < 1e-10
            assert [model.get_policy(s) for s in states] == [actions[i] for i in pi_ref]
            incremental = QLearningAgent(states, actions)
            max_step_q_error = 0.0
            flat = (transition for episode in subset for transition in episode)
            for transition, (i, j, reference_value) in zip(flat, reference_q(indexed, len(states), len(actions))):
                incremental.update(*transition)
                error = abs(incremental.get_q_value(states[i], actions[j]) - reference_value)
                max_step_q_error = max(max_step_q_error, error)
                assert error < 1e-10
            assert direct.q == incremental.q
            reference_checks.append({"seed": seed, "budget": budget,
                                     "model_p_max_error": float(np.max(np.abs(p_actual - p_ref))),
                                     "model_r_max_error": float(np.max(np.abs(r_actual - r_ref))),
                                     "model_v_max_error": float(np.max(np.abs(v_actual - v_ref))),
                                     "q_max_error_across_all_updates": max_step_q_error, **linear})
            avg_p_distance = statistics.mean(
                sum(abs(model.get_transition(s, a)[ns] - full_model.get_transition(s, a)[ns]) for ns in states)
                for s in states for a in actions)
            max_v_distance = max(abs(model.get_value(s) - full_model.get_value(s)) for s in states)
            for name, agent in [("model", model), ("q", direct)]:
                policy = {s: agent.get_policy(s) for s in states}
                metrics, rows = independent_evaluate(env_class, policy, states, seed_base=eval_seed)
                record = {"seed": seed, "episodes": budget, "method": name,
                          "transitions": len(indexed), "mean_return": metrics["mean_return"],
                          "target_ratio": metrics["target_ratio"], "b1_rate": metrics["b1_rate"],
                          "mean_steps": metrics["mean_steps"], "policy": policy,
                          "decision_counts": metrics["decision_counts"],
                          "policy_match_to_full_model": sum(policy[s] == full_policy[s] for s in states[1:]) / 8,
                          "unseen_pairs": sum(n == 0 for row in model.visit_counts.values() for n in row.values())}
                if name == "model":
                    record.update({"p_mean_l1_to_full": avg_p_distance,
                                   "v_max_abs_to_full": max_v_distance,
                                   "v_B9": model.get_value("B9"),
                                   "p_B3_from_B4_i1": model.get_transition("B4", "i1")["B3"],
                                   "r_B4_i1": model.get_reward("B4", "i1")})
                records.append(record)
                if seed == main_seed and name == "model":
                    main_models[budget] = model
                if seed == main_seed and (name == "model" and budget in verification_budgets or name == "q" and budget == 2000):
                    filename = f"evaluation_model_{budget}.csv" if name == "model" else "evaluation_offline_q.csv"
                    check_saved_rows(results / filename, rows)
                    main_traces[f"{name}_{budget}"] = metrics
            print(f"Audit seed={seed}, episodes={budget}: independent references and evaluations OK", flush=True)

    # Deliberately change decisions. These controls test evaluation sensitivity,
    # rather than relying on the two learned agents happening to differ.
    base_policy = {s: main_models[2000].get_policy(s) for s in states}
    controls = {}
    policies = {"learned": base_policy, "always_wait": dict.fromkeys(states, "w"),
                "always_i2": dict.fromkeys(states, "i2"),
                "change_only_B4_to_wait": {**base_policy, "B4": "w"},
                "change_only_B8_to_i1": {**base_policy, "B8": "i1"}}
    for name, policy in policies.items():
        metrics, rows = independent_evaluate(env_class, policy, states, seed_base=eval_seed)
        controls[name] = {"policy": policy, **metrics}
        write_csv(results / f"audit_control_{name}.csv", rows)
    assert controls["learned"]["mean_return"] != controls["always_wait"]["mean_return"]
    assert controls["learned"]["mean_return"] != controls["change_only_B4_to_wait"]["mean_return"]

    # Numeric changes at the prescribed budgets, including action ranking gaps.
    parameter_changes = []
    for budget in [500, 1000, 2000]:
        model = main_models[budget]
        margins = {}
        for state in states[1:]:
            values = sorted((model.get_action_value(state, action) for action in actions), reverse=True)
            margins[state] = values[0] - values[1]
        parameter_changes.append({"episodes": budget,
                                  "v_B9": model.get_value("B9"),
                                  "p_B3_from_B4_i1": model.get_transition("B4", "i1")["B3"],
                                  "r_B4_i1": model.get_reward("B4", "i1"), "action_margins": margins})
    summary = {"seeds": seeds, "budgets": BUDGETS, "evaluation_episodes": 500,
               "eval_seed_base": eval_seed,
               "verified_model_budgets": verification_budgets,
               "reference_checks": reference_checks, "main_traces": main_traces,
               "controls": controls, "parameter_changes": parameter_changes,
               "budget_records": records,
               "max_q_update_error": max(x["q_max_error_across_all_updates"] for x in reference_checks),
               "max_model_value_reference_error": max(x["model_v_max_error"] for x in reference_checks),
               "main_non_B1_done_transitions": main_non_b1_done}
    (results / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    flat = [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in records]
    # Model-specific diagnostics live in JSON; keep a rectangular shared CSV.
    common_keys = [key for key in flat[0] if all(key in row for row in flat)]
    write_csv(results / "audit_budgets.csv", [{key: row[key] for key in common_keys} for row in flat])
    make_audit_figure(summary)
    write_audit_report(summary)
    print("Audit complete: assignment3/audit.md and figures/sample_efficiency_audit.png", flush=True)
    return summary


def make_audit_figure(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained")
    records = summary["budget_records"]
    for method, label, color in [("model", "Model + VI", "#36699c"), ("q", "Offline Q", "#479b77")]:
        for key, ax, scale, title in [("mean_return", axes[0, 0], 1, "Undiscounted return"),
                                      ("b1_rate", axes[0, 1], 100, "B1 termination (%)"),
                                      ("policy_match_to_full_model", axes[1, 0], 100,
                                      "Policy agreement with same-seed\n2000-episode model (%)")]:
            matrix = np.array([[next(r[key] for r in records if r["method"] == method and
                                      r["episodes"] == budget and r["seed"] == seed) * scale
                                for budget in BUDGETS] for seed in summary["seeds"]])
            means, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
            ax.plot(BUDGETS, means, label=label, marker="o", color=color)
            ax.fill_between(BUDGETS, means - sd, means + sd, alpha=0.13, color=color)
            ax.set(title=title, xscale="log", xlabel="Training episodes (nested prefixes)")
            ax.set_xticks([10, 50, 200, 500, 2000], labels=[10, 50, 200, 500, 2000])
            ax.spines[["top", "right"]].set_visible(False)
    matrix = np.array([[next(r["p_mean_l1_to_full"] for r in records if r["method"] == "model" and
                              r["episodes"] == budget and r["seed"] == seed)
                        for budget in BUDGETS] for seed in summary["seeds"]])
    means, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
    axes[1, 1].plot(BUDGETS, means, color="#b57927", marker="o")
    axes[1, 1].fill_between(BUDGETS, means - sd, means + sd, color="#b57927", alpha=0.13)
    axes[1, 1].set(title="Mean transition L1 distance\nto own 2000-episode estimate",
                   xscale="log", xlabel="Training episodes (nested prefixes)", ylabel="Distance (not true-model error)")
    axes[1, 1].set_xticks([10, 50, 200, 500, 2000], labels=[10, 50, 200, 500, 2000])
    axes[1, 1].spines[["top", "right"]].set_visible(False)
    axes[0, 1].set_ylim(bottom=0)
    axes[1, 0].set_ylim(0, 100)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Audit: {len(summary['seeds'])} training datasets, 500 evaluation episodes each; shading = +/- 1 training-seed SD")
    fig.savefig(HERE / "figures/sample_efficiency_audit.png", dpi=170)
    plt.close(fig)


def write_audit_report(summary):
    from report_builder import table
    records = summary["budget_records"]
    rows = []
    for budget in BUDGETS:
        row = [budget]
        for name in ["model", "q"]:
            values = [r["mean_return"] for r in records if r["episodes"] == budget and r["method"] == name]
            row.append(f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}")
        rows.append(row)
    comparison = table(["训练轨迹数", "模型回报：训练种子均值 ± SD", "离线 Q 回报：训练种子均值 ± SD"], rows)
    controls = table(["控制策略", "平均回报", "B3 时间比例", "B1 终止率"],
                     [[name, f"{r['mean_return']:.3f}", f"{100*r['target_ratio']:.2f}%", f"{100*r['b1_rate']:.2f}%"]
                      for name, r in summary["controls"].items()])
    parameters = table(["轨迹数", "V̂(B9)", "P̂(B3|B4,i1)", "R̂(B4,i1)", "最小非终止动作优势"],
                       [[r["episodes"], f"{r['v_B9']:.5f}", f"{r['p_B3_from_B4_i1']:.5f}",
                         f"{r['r_B4_i1']:.5f}", f"{min(r['action_margins'].values()):.5f}"]
                        for r in summary["parameter_changes"]])
    counts = summary["controls"]["learned"]["decision_counts"]
    visits = table(["决策状态", *counts], [["访问步数", *counts.values()]])
    nonterminal = list(counts)[1:]
    differences = []
    for seed in summary["seeds"]:
        model = next(r for r in records if r["method"] == "model" and r["episodes"] == 2000 and r["seed"] == seed)
        direct = next(r for r in records if r["method"] == "q" and r["episodes"] == 2000 and r["seed"] == seed)
        differing_states = [s for s in nonterminal if model["policy"][s] != direct["policy"][s]]
        differences.append([seed, "、".join(differing_states) or "无", f"{model['mean_return']:.3f}", f"{direct['mean_return']:.3f}"])
    differences_table = table(["训练种子", "2000 条数据下的策略分歧", "模型回报", "Q 回报"], differences)
    residual = max(x["linear_solve_bellman_residual"] for x in summary["reference_checks"])
    trace_note = ("这些策略的完整轨迹哈希也相同。"
                  if len({x["trace_sha256"] for x in summary["main_traces"].values()}) == 1 else
                  "各次完整轨迹哈希已记录，可以区分不同策略的执行结果。")
    verified_budget_text = "/".join(map(str, summary["verified_model_budgets"]))
    full_records = [r for r in records if r["seed"] == summary["seeds"][0] and r["episodes"] == 2000]
    full_equal = full_records[0]["policy"] == full_records[1]["policy"]
    equality_note = ("本轮主实验两方法的完整贪心动作表相同，相同评估种子下执行轨迹相同。"
                     if full_equal else "本轮主实验两方法的完整贪心动作表不同，具体分歧与评估结果见下表。")
    large_models = [next(r for r in records if r["seed"] == summary["seeds"][0]
                         and r["episodes"] == n and r["method"] == "model") for n in [500, 1000, 2000]]
    large_equal = all(r["policy"] == large_models[-1]["policy"] for r in large_models)
    large_note = ("500/1000/2000 的完整策略相同，但模型参数和值仍变化。"
                  if large_equal else "500/1000/2000 的策略存在差异，具体动作与参数以主报告为准。")
    cutoff_note = ("因此，本轮主任务中两算法对时间上限的不同处理并未触发。"
                   if summary["main_non_B1_done_transitions"] == 0 else
                   "这些截断样本在 Q 中不自举，而平稳模型规划未加入剩余时间；这是需保留的建模边界。")
    content = f"""# 算法与实验独立复核

## 1. 复核结论与范围

本轮所有经验均由新种子重新交互采集；主训练种子为 {summary['seeds'][0]}，评估种子基数为 {summary['eval_seed_base']}。{equality_note} {large_note} 是否相同性能必须根据本轮结果判断，不能沿用旧运行的描述。主报告第 2.4 节的模型消融预算为 {verified_budget_text} 条。

前次的接口检查与简单手算测试不足以单独证明完整训练和评估正确。本次新增数组参考计算、线性方程求解、每步 TD 核对、独立评估器、故意改变策略的控制实验，以及更小预算的多训练种子重复。代码是可复现的本地核查，不是课程内部评分结果，也不是对所有输入的形式化证明。

## 2. 与生产实现独立的数值检查

- 对 {len(summary['reference_checks'])} 个“训练数据种子 × 数据预算”组合，从原始经验重建 NumPy 计数数组，核对全部 P̂/R̂ 与同步 Bellman 扫描结果；没有复用智能体的内部转移表来生成参考答案。
- 价值迭代值向量与独立数组实现的最大误差为 `{summary['max_model_value_reference_error']:.3e}`。对其贪心策略另解 `(I - γPπ)V = Rπ` 并检查 Bellman 最优残差，最大值 `{residual:.3e}`；这是对学到的经验模型的检查，不是对真实模型最优性的证明。
- 将 Q 更新写为独立数组 TD-error 形式，逐条对照生产 `update()`；所有组合、所有更新中的最大数值差为 `{summary['max_q_update_error']:.3e}`，一次完整 `learn()` 与逐次 `update()` 的表一致。
- 第二个评估器从 `reset()/step()` 重跑，并逐条对照 {verified_budget_text} 模型与最终 Q 各自的 500 条 CSV 记录，所有回报、步数、B3 次数、B1 事件和初态均与原记录一致；{trace_note}
- 当前主训练数据中，`done=True` 且下一状态不是 B1 的转移数为 **{summary['main_non_B1_done_transitions']}**。{cutoff_note} 一般情况下，模型仍按讲义做平稳状态规划，Q 则按 `done` 截断，不应称作精确有限时域规划。

## 3. 模型参数与动作排序

{parameters}

500、1000、2000 条前缀不是同一批数据，统计与价值也不同。{large_note} 贪心控制只执行动作的排序第一名，因此不改变排序的概率或价值变化可能形成性能平台。模型 V 是折扣规划值，评估回报是最多 200 步无折扣累计量，两者不应直接比较大小。

## 4. 评估器确实能区分不同策略

全部使用本轮同一组 500 个新评估环境种子，只改变策略动作：

{controls}

控制实验显示，改变经常访问的状态动作会改变性能，评估器并非对所有输入都返回同一数字。只改 B8 时，即使策略表不同，也可能因为从未访问该状态而得到相同记录；实际访问量如下（记录的是动作选择前的状态，含 reset 在 B1 的初次决策）：

{visits}

因此，原初态分布下的平均指标不能充分衡量所有九个状态的决策质量，尤其不能以它验证未访问状态。B8 控制实验是解释指标盲区，不是对环境重置规则的修改。

## 5. 更小预算与跨训练数据的补充学习曲线

种子为 {', '.join(map(str,summary['seeds']))}，每个种子独立采集 2000 条共享经验；每次从零训练两方法，使用前 10/20/25/50/100/200/500/1000/2000 条，均评估 500 条。主报告的 10/20 条结果也纳入上述逐种子独立复核。额外实验不混入原主任务的统一预算，也不按结果挑选展示种子。各预算是嵌套前缀，评估集沿用相同种子，因此不同预算不是独立样本，阴影/表格的 SD 描述训练数据变化而不是测试均值的置信区间。

{comparison}

![小预算及多训练种子的独立复核](figures/sample_efficiency_audit.png)

左上展示回报及种子间波动，右上展示 B1 终止率，左下展示与**各自同种子 2000 条模型策略**的一致率，右下展示平均转移分布 L1 距离。右下的参照仍是有限样本估计，2000 条位置为零由定义决定，不能将其称为真实模型误差或证明模型无偏。

{differences_table}

单种子的大预算曲线只能说明这一条学习过程在这些点上没有翻转动作。更小预算和跨训练数据重复能检查是否存在尚未覆盖充分的区域，以及两方法对样本变化的不同反应；固定 α 的 Q 也可能随新增样本发生退步，所以不应预设每条学习曲线都单调上升。必须保留作业要求的 500/1000/2000 结果，不以补充曲线替换或人为制造差异。

## 6. 复现

```powershell
python assignment3/audit_experiments.py
```

本机可使用现有 `D:\\miniconda3\\envs\\Contest\\python.exe`，无需下载依赖。全精度诊断在本地 `results/audit_summary.json`，逐预算表在 `results/audit_budgets.csv`；这些日志继续由 Git 忽略。智能体算法文件在本次复核中未修改。
"""
    (HERE / "audit.md").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    run_audit()
