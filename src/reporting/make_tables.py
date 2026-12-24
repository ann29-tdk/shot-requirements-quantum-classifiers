import json, os, re, shutil
import numpy as np, pandas as pd

from src.reporting import figures as F
from src.training import models as M

C = M.CACHE
RESULTS = os.path.join(M.ROOT, "results")
RAW = os.path.join(RESULTS, "raw")
TABLES = os.path.join(RESULTS, "tables")
COPY = {
    "rivals": "stopping_rules",
    "cap": "cap",
    "policy": "policies",
    "audit": "audit",
    "scale": "sizes",
    "predict": "prediction",
    "weight": "hedge_weight",
    "levels": "levels_one_input",
    "population_levels": "levels_all_inputs",
    "classical": "classical_models",
    "learn": "learned_factor",
    "four": "four_classes",
    "four_level": "four_classes_worst_inputs",
    "heads_level": "readouts_worst_inputs",
    "classes": "number_of_classes",
    "settings": "two_settings",
    "drift": "drift",
    "batchcost": "batch_cost",
    "timing": "run_time",
    "recorded": "recorded_shots",
    "recorded_wrong": "recorded_shots_wrong",
}
PAPER = {
    "table1_tasks": (
        "TAB_TASKS",
        "Table 1. The six tasks",
        [
            "Task",
            "Training inputs",
            "Validation inputs",
            "Test inputs",
            "Accuracy of the circuits (%)",
            "Accuracy of logistic regression (%)",
            "Accuracy of the perceptron (%)",
            "Median margin",
            "Margin below 0.05 (%)",
        ],
    ),
    "table2_circuits": (
        "TAB_CIRCUITS",
        "Table 2. Circuit architectures",
        [
            "Name",
            "Qubits",
            "Uploads",
            "Layers per block",
            "Trained angles",
            "Surrogate terms",
            "Two-qubit gates after compilation",
        ],
    ),
    "table3_surrogates": (
        "TAB_SURROGATES",
        "Table 3. Surrogates of different quality",
        ["Surrogate", "Regret (nats)", "Same label (%)", "Shots per input, w=1", "Shots per input, w=0.8"],
    ),
    "table4_shots": (
        "TAB_SHOTS",
        "Table 4. Mean shots per input",
        [
            "Task",
            "Seven looks, Hoeffding",
            "Seven looks, group sequential",
            "Seven looks, no surrogate",
            "Seven looks, hedged",
            "Every shot, no surrogate",
            "Every shot, hedged",
            "Every shot, exact surrogate",
            "No answer, group sequential (%)",
            "No answer, hedged (%)",
        ],
    ),
    "table5_stopping_rules": (
        "TAB_RULES",
        "Table 5. Stopping rules without and with a certificate",
        [
            "Rule",
            "Shots per input",
            "Wrong label, mean (%)",
            "Inputs with an error above 1% (%)",
            "No answer (%)",
            "Class accuracy (%)",
        ],
    ),
    "table6_audit": (
        "TAB_AUDIT",
        "Table 6. Audits with 500 inputs",
        [
            "Surrogate",
            "Same label (%)",
            "Answered by the surrogate (%)",
            "Shots per input before",
            "Shots per input after",
            "Violations (%)",
        ],
    ),
    "table7_more_qubits": (
        "TAB_SCALE",
        "Table 7. Circuits with 4 to 16 qubits",
        [
            "Qubits",
            "Angles per product",
            "Surrogate terms",
            "Regret (nats)",
            "Same label (%)",
            "Shots, truncated surrogate",
            "Shots, exact surrogate",
            "Shots, no surrogate",
        ],
    ),
    "table8_four_classes": (
        "TAB_FOUR",
        "Table 8. Four classes",
        [
            "Task",
            "Accuracy (%)",
            "Same label (%)",
            "Shots, no surrogate",
            "Shots, exact surrogate",
            "Shots, two-angle products",
            "Shots, overconfident surrogate",
            "No answer (%)",
        ],
    ),
    "table9_drift": (
        "TAB_DRIFT",
        "Table 9. Devices whose trained angles move after half of 20,000 inputs",
        [
            "Move of the angles (rad)",
            "Changed labels (%)",
            "One audit, wrong labels",
            "One audit, streams above the allowance (%)",
            "One audit, shots per input",
            "Running audit, wrong labels",
            "Running audit, streams above the allowance (%)",
            "Running audit, shots per input",
            "No audit, shots per input",
        ],
    ),
}


def put(d, name):
    d.to_csv(os.path.join(RAW, name + ".csv"), index=False, float_format="%.8g")
    print(f"raw/{name}.csv {d.shape[0]} rows")


def number(cell):
    return re.sub(r"(?<=\d),(?=\d{3})", "", cell)


def paper_table(name, body, columns):
    rows, group = [], 0
    for line in body.split("\n"):
        if line == "\\midrule":
            group += 1
            continue
        cells = [c.strip().replace("$<$", "<").replace("\\%", "%") for c in line.rstrip("\\ ").split(" & ")]
        first = cells[0].split(", ") if name == "table7_more_qubits" else cells[:1]
        rows.append(first + cells[1:] + [("no", "yes")[group > 0]])
    d = pd.DataFrame(rows, columns=columns + ["Certificate"])
    return d if name == "table5_stopping_rules" else d.drop(columns="Certificate")


def markdown(d):
    lines = [d.columns, ["---"] + ["---:"] * (d.shape[1] - 1), *d.values]
    return "\n".join("| " + " | ".join(x) + " |" for x in lines)


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(TABLES, exist_ok=True)
    put(F.task_means(), "rules_one_qubit")
    put(F.surrogate_table(), "surrogates")
    put(F.noise_table(), "devices")
    q = F.head_points().groupby(["task", "circuit", "readout", "seed"], as_index=False)
    put(
        q.agg(
            accuracy=("acc", "first"),
            log_loss=("nll", "first"),
            sum_abs_weights=("scale", "first"),
            k_inf_mean=("kinf", "mean"),
            shots_hedged=("hedge", "mean"),
            shots_no_surrogate=("mix", "mean"),
            no_answer=("hedge_un", "mean"),
        ),
        "readouts",
    )
    for a, b in COPY.items():
        put(pd.read_csv(os.path.join(C, a + ".csv")), b)
    z = np.load(os.path.join(C, "curve.npz"))
    d = {"p": z["p"], "floor": z["floor"]}
    for k in ("exact", "hedge", "mix", "gs7", "hoeff7"):
        d[k + "_shots"], d[k + "_no_answer"] = z[k][:, 0], z[k][:, 3]
    put(pd.DataFrame(d), "one_input")
    shutil.copy(os.path.join(C, "numbers.json"), RESULTS)
    N = json.load(open(os.path.join(C, "numbers.json")))
    pages = ["# Tables of the paper"]
    for name, (key, title, columns) in PAPER.items():
        d = paper_table(name, N[key], columns)
        d.map(number).to_csv(os.path.join(TABLES, name + ".csv"), index=False)
        print(f"\n{title}")
        print(d.to_string(index=False))
        pages += [f"## {title}", f"`{name}.csv`", markdown(d)]
    with open(os.path.join(TABLES, "README.md"), "w") as f:
        f.write("\n\n".join(pages) + "\n")
