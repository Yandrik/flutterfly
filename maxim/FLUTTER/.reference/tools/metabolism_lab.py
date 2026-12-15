"""Offline reaction-accounting laboratory, NOT a FLUTTER simulation backend.

Four anonymous compound classes. All stocks use integer energy-equivalent units.
No preset species: a finite enzyme allocation determines reaction capacities.
The included fixed-genotype experiments are feasibility controls, not evolution.
"""
from dataclasses import dataclass, field
import argparse
import json
from pathlib import Path

K = 4
BUDGET = 100

@dataclass(frozen=True)
class Enzymes:
    direct: int
    synth: tuple[int, ...]
    digest: tuple[int, ...]

    def __post_init__(self):
        a = (self.direct, *self.synth, *self.digest)
        if len(self.synth) != K or len(self.digest) != K or any(type(v) is not int or v < 0 for v in a) or sum(a) > BUDGET:
            raise ValueError('Invalid enzyme allocation')

@dataclass
class Cell:
    enzymes: Enzymes
    energy: int = 100
    alive: bool = True
    direct_gain: int = 0
    released: int = 0
    digested: int = 0
    digest_gain: int = 0

@dataclass
class Patch:
    cells: list[Cell]
    sun: int = 0
    compounds: list[int] = field(default_factory=lambda: [0]*K)
    input_total: int = 0
    dissipation: int = 0
    ticks: int = 0
    stock_cap: int = 4096
    cell_cap: int = 1024
    basal: int = 12
    lifetime: int = 64
    initial: int = field(init=False)

    def __post_init__(self):
        if len(self.compounds) != K or self.lifetime < 1 or self.stock_cap < 1 or self.cell_cap < 1 or self.basal < 0:
            raise ValueError('Invalid patch settings')
        if self.sun < 0 or any(v < 0 for v in self.compounds) or any(c.energy < 0 or not c.alive and c.energy for c in self.cells):
            raise ValueError('Invalid stock')
        self.initial = self.stock()

    def stock(self):
        return self.sun + sum(self.compounds) + sum(c.energy for c in self.cells)

    def check(self):
        assert self.stock() + self.dissipation == self.initial + self.input_total
        assert self.sun >= 0 and all(v >= 0 for v in self.compounds) and all(c.energy >= 0 for c in self.cells)

    def step(self, external: int):
        if type(external) is not int or external < 0:
            raise ValueError('External input must be a nonnegative integer')
        self.input_total += external
        self.sun += external
        # Sunshine in this toy patch is a replenished stock, not physical photons.
        self.dissipation += max(0, self.sun-self.stock_cap)
        self.sun = min(self.sun, self.stock_cap)
        old = self.compounds[:]
        # Snapshot demand/resolve; floors never over-grant. Unallocated remainder stays.
        # Direct route: slow, high ATP-equivalent yield. Synthesis: higher throughput,
        # lower immediate yield plus an exported energy-rich intermediate. No free energy.
        claims = [v for c in self.cells for v in ((c.enzymes.direct//2, *(x for x in c.enzymes.synth)) if c.alive else (0,)*(K+1))]
        grants = allocate(self.sun, claims)
        self.sun -= sum(grants)
        meals = [[0]*K for _ in self.cells]
        for k in range(K):
            got = allocate(old[k], [c.enzymes.digest[k] if c.alive else 0 for c in self.cells])
            self.compounds[k] -= sum(got)
            for i, g in enumerate(got):
                meals[i][k] = g
        for i, c in enumerate(self.cells):
            if not c.alive:
                continue
            direct, *synthesis = grants[i*(K+1):(i+1)*(K+1)]
            gain = direct*80//100
            self.dissipation += direct-gain
            c.energy += gain
            c.direct_gain += gain
            for k, g in enumerate(synthesis):
                immediate, stored = g*35//100, g*50//100
                c.energy += immediate
                c.direct_gain += immediate
                c.released += stored
                self.compounds[k] += stored
                self.dissipation += g-immediate-stored
            for g in meals[i]:
                gain = g*80//100
                c.energy += gain
                c.digested += g
                c.digest_gain += gain
                self.dissipation += g-gain
            cost = min(c.energy, self.basal)
            c.energy -= cost
            self.dissipation += cost
            if c.energy == 0:
                c.alive = False
            overflow = max(0, c.energy-self.cell_cap)
            c.energy -= overflow
            self.dissipation += overflow
        for k, v in enumerate(self.compounds):
            decay = (v+self.lifetime-1)//self.lifetime
            v -= decay
            overflow = max(0, v-self.stock_cap)
            self.compounds[k] = v-overflow
            self.dissipation += decay+overflow
        self.ticks += 1
        self.check()


def allocate(stock: int, claims: list[int]) -> list[int]:
    if stock < 0 or any(v < 0 for v in claims):
        raise ValueError('Negative stock or claim')
    total = sum(claims)
    if total == 0:
        return [0]*len(claims)
    available = min(stock, total)
    return [v*available//total for v in claims]


def trial(name, allocations, supply, lifetime, ticks=200):
    p = Patch([Cell(g) for g in allocations], lifetime=lifetime)
    for _ in range(ticks):
        p.step(supply)
    return dict(name=name, ticks=ticks, supply=supply, lifetime=lifetime,
                cells=[dict(energy=c.energy, alive=c.alive, released=c.released, consumed=c.digested,
                            recovered=c.digest_gain, direct_gain=c.direct_gain) for c in p.cells],
                sun=p.sun, compounds=p.compounds, input_total=p.input_total,
                initial=p.initial, dissipation=p.dissipation, final_stock=p.stock(),
                ledger_residual=p.initial+p.input_total-p.stock()-p.dissipation)


def demonstration():
    z=(0,)*K
    direct=Enzymes(100,z,z)
    synthesis=Enzymes(0,(100,0,0,0),z)
    digestion=Enzymes(0,z,(100,0,0,0))
    generalist=Enzymes(20,(40,0,0,0),(40,0,0,0))
    return [trial('direct_pair', [direct,direct], 100, 64),
            trial('producer_consumer', [synthesis,digestion],100,64),
            trial('wrong_compound', [synthesis,Enzymes(0,z,(0,100,0,0))],100,64),
            trial('consumer_alone', [digestion],100,64),
            trial('short_lived', [synthesis,digestion],100,1),
            trial('scarce_input', [synthesis,digestion],20,64),
            trial('generalist_pair',[generalist,generalist],100,64)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, help='Explicitly write the demonstration JSON')
    a=p.parse_args(); text=json.dumps(demonstration(),indent=2)
    if a.output: a.output.write_text(text+'\n',encoding='utf8')
    else: print(text)

if __name__ == '__main__':
    main()
