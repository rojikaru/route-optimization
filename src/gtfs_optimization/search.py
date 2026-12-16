"""Shared accounting, simulated annealing and constrained NSGA-II."""

from dataclasses import dataclass
from math import exp, log
from random import Random
from statistics import fmean

from .evaluate import Evaluation, Evaluator
from .routes import Network, Operators, served

CONFIGURATIONS = {
    "K1": ("annealing", True, "none"),
    "K2": ("nsga2", True, "mandatory"),
    "K2-general": ("nsga2", True, "general"),
    "K3": ("nsga2", False, "general"),
}


@dataclass(frozen=True)
class Candidate:
    network: Network
    score: Evaluation
    violation: float

    @property
    def objectives(self) -> tuple[float, float]:
        return self.score.att, self.score.cost


def dominates(a: Candidate, b: Candidate) -> bool:
    if a.violation or b.violation:
        return a.violation < b.violation
    x, y = a.objectives
    u, v = b.objectives
    return x <= u and y <= v and (x < u or y < v)


def fronts(population: list[Candidate]) -> list[list[int]]:
    beaten = [[] for _ in population]
    counts = [0 for _ in population]
    for j, candidate in enumerate(population):
        for i, earlier in enumerate(population[:j]):
            if dominates(earlier, candidate):
                beaten[i].append(j)
                counts[j] += 1
            elif dominates(candidate, earlier):
                beaten[j].append(i)
                counts[i] += 1
    layer = [i for i, n in enumerate(counts) if n == 0]
    ranked = []
    while layer:
        ranked.append(layer)
        next_layer = []
        for i in layer:
            for j in beaten[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    next_layer.append(j)
        layer = next_layer
    return ranked


def crowding(population: list[Candidate], layer: list[int]) -> dict[int, float]:
    distance = dict.fromkeys(layer, 0.0)
    if len(layer) <= 2:
        return dict.fromkeys(layer, float("inf"))
    for axis in range(2):
        values = {i: population[i].objectives[axis] for i in layer}
        order = sorted(layer, key=values.__getitem__)
        spread = values[order[-1]] - values[order[0]]
        if spread <= 0 or spread == float("inf") or spread != spread:
            continue
        distance[order[0]] = distance[order[-1]] = float("inf")
        for prev, mid, nxt in zip(order, order[1:], order[2:], strict=False):
            distance[mid] += (values[nxt] - values[prev]) / spread
    return distance


def ranked(population: list[Candidate]) -> list[Candidate]:
    ordered = []
    for layer in fronts(population):
        distance = crowding(population, layer)
        ordered.extend(population[i] for i in sorted(layer, key=distance.__getitem__, reverse=True))
    return ordered


def hypervolume(points, ref=(1.1, 1.1)) -> float:
    right, ceiling = ref
    area = 0.0
    for x, y in sorted(points):
        if x < right and y < ceiling:
            area += (right - x) * (ceiling - y)
            ceiling = y
    return area


class Ledger:
    def __init__(self, evaluator: Evaluator, protect: bool):
        self.evaluator = evaluator
        self.protect = protect
        self.archive: list[Candidate] = []
        self.evaluations = 0
        self.rejections = 0
        self.trace: list[dict] = []
        self.mandatory = evaluator.access.mandatory

    def submit(self, network: Network) -> Candidate:
        score = self.evaluator.evaluate(network)
        candidate = Candidate(network, score, score.violation(self.evaluator, self.protect))
        self.evaluations += 1
        if not candidate.violation and not any(
            a.objectives == candidate.objectives or dominates(a, candidate) for a in self.archive
        ):
            self.archive = [a for a in self.archive if not dominates(candidate, a)]
            self.archive.append(candidate)
        return candidate

    def snapshot(self):
        base = self.evaluator.baseline
        points = [(a.score.att / base.att, a.score.cost / base.cost) for a in self.archive]
        self.trace.append(
            {
                "evaluations": self.evaluations,
                "hv": hypervolume(points),
                "hv_capped": hypervolume(points, (1.1, 1.0)),
                "att": min(a.score.att for a in self.archive if a.score.cost <= base.cost + 1e-9),
            }
        )


def mutated(network: Network, operators: Operators, rng: Random, count: int) -> Network:
    for _ in range(count):
        for _ in range(16):
            child = operators.mutate(network, rng)
            if child != network:
                network = child
                break
    return network


def nsga2(operators, ledger, priority, budget, rng, pop_size=50):
    population = [ledger.submit(operators.baseline)]
    for _ in range(pop_size - 1):
        proposal = mutated(operators.baseline, operators, rng, rng.randint(1, 10))
        population.append(ledger.submit(proposal))
    ledger.snapshot()
    while ledger.evaluations < budget:
        ordered = ranked(population)
        children = []
        for _ in range(min(pop_size, budget - ledger.evaluations)):
            # A tournament samples two uniformly and selects by rank and crowding.
            a = min(rng.randrange(len(ordered)), rng.randrange(len(ordered)))
            b = min(rng.randrange(len(ordered)), rng.randrange(len(ordered)))
            parent = ordered[a].network
            if rng.random() < 0.9:
                parent = operators.crossover(parent, ordered[b].network, priority)
            child = mutated(parent, operators, rng, rng.randint(1, 3))
            children.append(ledger.submit(child))
        population = ranked(population + children)[:pop_size]
        ledger.snapshot()


def scalar(candidate, base, w):
    return w * candidate.score.att / base.att + (1.0 - w) * candidate.score.cost / base.cost


def proposal(operators, ledger, current, rng):
    # Early rejection never spends an exact-evaluation slot. Bound retries.
    for _ in range(5):
        network = mutated(current, operators, rng, 1)
        active = served(network)
        missing = ledger.mandatory - active
        if network != current and not missing:
            mask = ledger.evaluator.active_stations(network)
            if not any(ledger.evaluator.access.failures(mask)[:2]):
                return network
        ledger.rejections += 1
    return current


def annealing(operators, ledger, budget, rng):
    baseline = ledger.evaluator.baseline
    reserve, extra = divmod(budget, 9)
    for idx in range(9):
        weight = (idx + 1) / 10
        slots = reserve + int(idx < extra)
        current = ledger.submit(operators.baseline)
        draws = min(slots - 1, 100 if budget >= 10_000 else max(1, slots * 9 // 100))
        delta = []
        for _ in range(draws):
            member = ledger.submit(proposal(operators, ledger, current.network, rng))
            if not member.violation:
                delta.append(
                    max(0.0, scalar(member, baseline, weight) - scalar(current, baseline, weight))
                )
        uphill = [value for value in delta if value > 0.0]
        temperature = fmean(uphill) / log(2) if uphill else 0.005
        steps = slots - draws - 1
        for step in range(steps):
            member = ledger.submit(proposal(operators, ledger, current.network, rng))
            if member.violation:
                continue
            change = scalar(member, baseline, weight) - scalar(current, baseline, weight)
            temp = temperature * 0.01 ** (step / max(1, steps - 1))
            if change <= 0.0 or rng.random() < exp(-change / temp):
                current = member
        ledger.snapshot()


def optimize(config, operators, evaluator, budget, seed):
    algorithm, protect, priority_rule = CONFIGURATIONS[config]
    ledger = Ledger(evaluator, protect)
    # Independent K1 stream. K2-general and K3 share an initial population.
    rng = Random(seed if algorithm == "nsga2" else seed + 100_000)
    if algorithm == "annealing":
        annealing(operators, ledger, budget, rng)
    else:
        priority = (
            evaluator.access.mandatory
            if priority_rule == "mandatory"
            else served(operators.baseline)
        )
        nsga2(operators, ledger, priority, budget, rng)
    return ledger
