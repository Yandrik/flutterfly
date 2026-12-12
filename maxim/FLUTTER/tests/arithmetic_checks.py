"""Independent host-side property checks of two integer formulas in sim.wgsl.
These are NOT a WGSL execution test or Rust build."""
import random
rng = random.Random(42)
for _ in range(10000):
    demands = [rng.randrange(65) for _ in range(rng.randrange(1, 257))]
    available = rng.randrange(4097)
    total = sum(demands)
    granted = [d * min(total, available) // total if total else 0 for d in demands]
    assert sum(granted) <= available
    assert all(0 <= a <= d for a, d in zip(granted, demands))
    assert total > available or granted == demands
for _ in range(1000):
    g = 8
    field = [rng.randrange(4097) for _ in range(g*g)]
    def v(x, y): return field[(y%g)*g+x%g]
    next_field = [v(x,y)-4*(v(x,y)//16)+sum(v(x+dx,y+dy)//16 for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]) for y in range(g) for x in range(g)]
    assert sum(next_field) == sum(field)
    assert min(next_field) >= 0
print('PASS: 10,000 proportional-allocation fixtures; 1,000 conservative periodic diffusion fixtures (Python formulas only).')
