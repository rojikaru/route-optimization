"""Produce the follow-up summary, figures, and machine-readable result tables."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCH = ("mumford1", "mumford2", "mumford3")
PROVENANCE = "https://lirias.kuleuven.be/retrieve/514374e5-d61c-4067-b4a3-efff422ed3cd#page=14"
METHODS = {"K1": "#235789", "K2": "#007d70"}
RANK = {"uniform_expected": "Випадковий", "hand_heuristic": "Евристика", "mlp": "MLP", "gnn": "GNN"}
SENS = {
    "beta_half": "Половинне спадання попиту",
    "beta_double": "Подвоєне спадання попиту",
    "population_only": "Тяжіння за населенням",
    "transfer_10_min": "Штраф пересадки 10 хв",
    "peak_16_19": "Вечірні ваги 16:00–19:00",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fm(number, decimals=2):
    return f"{number:.{decimals}f}".replace(".", ",")


def rows_text(rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def holdout_figure(holdout, out):
    fig, ax = plt.subplots(figsize=(7.4, 4.0), layout="constrained")
    positions = np.arange(len(BENCH))
    for offset, (name, color) in zip((-0.17, 0.17), METHODS.items(), strict=True):
        gaps = [row["signed_gap_pct"] for row in holdout["summary"] if row["method"] == name]
        ax.bar(positions + offset, gaps, 0.3, label=name, color=color)
    ax.axhline(5, linestyle="--", color="#ae411b", label="Межа H4 (5 %)")
    ax.set(
        xticks=positions,
        xticklabels=[f"Mumford{i}" for i in range(1, 4)],
        ylabel="Різниця з опублікованим ATT, %",
    )
    ax.legend(frameon=False)
    fig.savefig(out / "mumford-gap.png", dpi=220, facecolor="white")
    plt.close(fig)


def ranking_figure(ranking, out):
    fig, ax = plt.subplots(figsize=(7.4, 4.0), layout="constrained")
    positions = np.arange(len(RANK))
    scores = ranking["results"]
    feasible = [100 * scores[name]["overall"]["first_feasible_rate"] for name in RANK]
    pareto = [100 * scores[name]["overall"]["first_pareto_rate"] for name in RANK]
    ax.bar(positions - 0.17, feasible, 0.3, color="#235789", label="Допустима перша зміна")
    ax.bar(positions + 0.17, pareto, 0.3, color="#007d70", label="Допустима й недомінована")
    ax.set(
        xticks=positions, xticklabels=list(RANK.values()), ylabel="Частка пулів, %", ylim=(0, 108)
    )
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2)
    fig.savefig(out / "ranker-choices.png", dpi=220, facecolor="white")
    plt.close(fig)


def bench_table(holdout):
    return rows_text(
        (
            r["instance"].capitalize(),
            r["method"],
            fm(r["best_att_min"], 3),
            fm(r["median_att_min"], 3),
            fm(r["published_best_att_min"]),
            fm(r["signed_gap_pct"]),
        )
        for r in holdout["summary"]
    )


def ranking_table(ranking):
    out = []
    for key, label in RANK.items():
        score = ranking["results"][key]["overall"]
        out.append(
            (
                label,
                fm(100 * score["first_feasible_rate"], 1),
                fm(100 * score["first_pareto_rate"], 1),
                fm(100 * score["top3_feasible_rate"], 1),
                fm(score["top3_regret_mean_s"], 6),
            )
        )
    return rows_text(out)


def sensitivity_table(sensitivity):
    rows = []
    for case, title in SENS.items():
        selected = [r for r in sensitivity["rows"] if r["case"] == case]
        fields = [title]
        for name in ("K1", "K2", "K2-general", "K3"):
            row = next(r for r in selected if r["configuration"] == name)
            gain = row["passenger_gain_s"]
            mark = " ✓" if row["cost_cap_and_gain"] else ""
            fields.append(f"{fm(gain, 4)}{mark}" if gain is not None else "немає зв’язності")
        rows.append(fields)
    return rows_text(rows)


def report(development, holdout, labels, ranking, sensitivity):
    total = len(development["runs"]) + len(holdout["runs"])
    fresh = sum(row["fresh_evaluations"] for row in development["runs"] + holdout["runs"])
    attempted = sum(row["label_calls"] for row in labels["ledger"])
    counts = labels["counts"]
    totals = ranking["results"]
    n = counts["test_pools"]
    graph = totals["gnn"]["overall"]
    control = totals["mlp"]["overall"]
    gnn_pareto = round(n * graph["first_pareto_rate"])
    mlp_pareto = round(n * control["first_pareto_rate"])
    gnn_feasible = round(n * graph["first_feasible_rate"])
    mlp_feasible = round(n * control["first_feasible_rate"])
    verdict = "виконана" if ranking["advance_to_k4"] else "не виконана"
    stress = [row for row in sensitivity["rows"] if row["case"] != "original"]
    jointly_better = sum(row["cost_cap_and_gain"] for row in stress)
    max_gain = max(row["passenger_gain_s"] for row in stress if row["passenger_gain_s"] is not None)
    return f"""# Додаткові експерименти грудневого прототипу

## 1 Перевірка пошуку на еталонних мережах

Виконано {total} запусків K1 та K2 з бюджетом 10 000 оцінюваних позицій на запуск. Нового
обчислення потребували {format(fresh, ",").replace(",", " ")} позицій. Параметри ініціалізації обирали за Mandl4 та Mumford0.
На Mumford1–3 використано заздалегідь визначені параметри й десять окремих зерен. Вимагалося
задане число двобічних маршрутів, допустима кількість станцій у кожному маршруті та
зв’язність усіх пар. Пішохідні переходи вимкнено. Штраф пересадки становив 5 хв.

Матриці тривалостей і попиту для Mumford збігаються з матрицями авторського додатка. Файли
авторських сценаріїв відтворили 21,558, 24,231 і 26,966 хв для Mumford1–3 відповідно.
Це результати з опублікованих файлів. У таблиці для порівняння використано найкращі значення
з п’яти запусків, наведені у статті. Для власних переможців точний розрахунок часу й
кількості пересадок перевірено на двох графових представленнях.
[Wens і Vansteenwegen, таблиця 4]({PROVENANCE})

Таблиця 1 Час поїздки на відкладених мережах Mumford

| Мережа | Метод | Найкращий ATT, хв | Медіана ATT, хв | Літературний ATT, хв | Різниця, % |
|---|---|---:|---:|---:|---:|
{bench_table(holdout)}

Для H4 використовувався найкращий допустимий ATT без обмеження C. K2 не досяг межі 5 % на
жодній із трьох мереж. Імітація відпалу дала нижчий найкращий ATT на всіх трьох еталонах.
У львівському пілоті порівняння за гіпероб’ємом оцінювало також тривалість маршрутів.
Отже, результати характеризують різні критерії якості пошуку.

![](figures/mumford-gap.png){{width=15cm}}

Рис. 1 Відхилення середнього часу поїздки від опублікованого значення

## 2 Відбір кінцевих змін графовою мережею

Оцінено {attempted} кандидатів у десяти окремих траєкторіях. Після усунення спільних станів між
частинами залишилося {counts["train_candidates"]} навчальних, {counts["validation_candidates"]}
валідаційних і {counts["test_candidates"]} тестових прикладів. Дві тестові траєкторії містять
{counts["test_pools"]} набори змін. Тривалість підготовки міток становила
{fm(labels["elapsed_seconds"], 1)} с. Порівняння моделей виконано за {fm(ranking["seconds"], 1)} с
на відеокарті NVIDIA GeForce RTX 5060 Laptop GPU.

Для обох навчених моделей застосовано однакові дообчислювальні ознаки станцій, локальні
ознаки зміни й однакову ширину моделі. Графова нейронна мережа (GNN) двічі передає повідомлення
за орієнтованими ребрами. Багатошаровий перцептрон (MLP) використовує ті самі ознаки без
передавання між станціями. Точне оцінювання після зміни визначає допустимість і втрату
якості відносно найкращого можливого рішення в кожному наборі.
[Morozov та ін., дослідження кінцевих змін]({"https://doi.org/10.3390/smartcities9110191"})

Таблиця 2 Відбір змін у 24 тестових наборах

| Метод | Допустима 1-ша, % | Парето 1-ша, % | Допустима з 3, % | Втрата з 3, с |
|---|---:|---:|---:|---:|
{ranking_table(ranking)}

Графова модель вибрала допустиму недоміновану зміну першою у {gnn_pareto} з {n} наборів.
MLP досяг {mlp_pareto} з {n}. За допустимістю першої зміни GNN має {gnn_feasible} з {n},
MLP — {mlp_feasible} з {n}. Умова впровадження GNN у пошук K4 за цим пілотом {verdict}. Для наступної перевірки потрібні нові траєкторії та порівняння за однакового
числа точних оцінок. Середні відхилення в таблиці характеризують модельні рейтинги.

![](figures/ranker-choices.png){{width=15cm}}

Рис. 2 Допустимість і недомінованість першої запропонованої зміни

## 3 Чутливість результатів для Львова

Для K1, K2, K2-general та K3 використано чотири зафіксовані варіанти з грудневого пілота.
Змінювали параметр спадання попиту, використовували лише населення для моделі тяжіння,
подвоювали штраф пересадки або підставляли ваги ребер для 16:00–19:00. Для вечірніх ваг
використано {format(sensitivity["peak_training"]["fit_segments"], ",").replace(",", " ")} навчальних спостережень,
з підтримкою щонайменше п’ятьох спостережень для {sensitivity["peak_training"]["supported_edges"]}
ребер. За меншої підтримки застосовано розклад. Повторний пошук маршрутів у цих режимах
становить окремий експеримент.

Таблиця 3 Модельний виграш ATT, с на поїздку

| Налаштування | K1 | K2 | K2-general | K3 |
|---|---:|---:|---:|---:|
{sensitivity_table(sensitivity)}

Знак ✓ означає скорочення ATT зі збереженням обмеження C за відповідними вагами.
У {jointly_better} з {len(stress)} комбінацій сценарію й нового налаштування виконано обидві
умови. Найбільше модельне скорочення ATT становило {fm(max_gain, 4)} с на поїздку.
За вечірніх ваг варіант K2 вийшов за обмеження C. Дані про фактичні поїздки пасажирів
і новий період спостережень потрібні для висновків про практичний виграш.
"""


def build(args):
    development = read(args.development)
    holdout = read(args.holdout)
    labels = read(args.gnn / "labels.json")
    ranking = read(args.gnn / "ranking/ranking.json")
    sensitivity = read(args.sensitivity)
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    holdout_figure(holdout, figures)
    ranking_figure(ranking, figures)
    (args.out / "Грудневі дослідження.md").write_text(
        report(development, holdout, labels, ranking, sensitivity), encoding="utf-8"
    )
    pd.DataFrame(holdout["summary"]).to_csv(args.out / "mumford-summary.csv", index=False)
    pd.DataFrame(sensitivity["rows"]).to_csv(args.out / "lviv-sensitivity.csv", index=False)
    pd.DataFrame(
        [{"method": name, **row["overall"]} for name, row in ranking["results"].items()]
    ).to_csv(args.out / "gnn-ranking.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--development", type=Path, default=Path("out/mumford-development/results.json")
    )
    parser.add_argument("--holdout", type=Path, default=Path("out/mumford-holdout/results.json"))
    parser.add_argument("--gnn", type=Path, default=Path("out/gnn-pilot"))
    parser.add_argument("--sensitivity", type=Path, default=Path("out/lviv-sensitivity.json"))
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args())
