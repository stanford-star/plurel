"""A prior chooses structures as well as mechanisms; an authored family keeps its declared structure.

These small priors produce anonymous synthetic tables. They offer structural diversity,
while authored schemas express domain choices. A row-count seed is separate from a data seed.
"""

if not __debug__:
    raise SystemExit("the checks are assert statements, which python -O drops: run without -O")

from plurel import IntegersRange, SchemaPrior, TablePrior
from plurel.prior import ColumnPrior, DagPrior, LinkPrior, SizePrior, TablesPrior

table_prior = TablePrior(
    dag=DagPrior(count=IntegersRange(4, 6)), columns=ColumnPrior(count=IntegersRange(3, 4))
)
table = table_prior.realize(seed=1)
frame = table.sample(100, seed=10)
assert len(frame) == 100
assert frame.equals(table.sample(100, seed=10))

schema_prior = SchemaPrior(
    tables=TablesPrior(count=IntegersRange(2, 3)),
    sizes=SizePrior(entity=IntegersRange(20, 30), activity=IntegersRange(50, 80)),
    links=LinkPrior(level_count=IntegersRange(1, 2), cluster_count=IntegersRange(1, 2)),
    table_prior=table_prior,
)
schema = schema_prior.realize(seed=1)
rows = schema_prior.rows(schema, seed=2)
frames = schema.sample(rows, seed=10)
assert {name: len(frame) for name, frame in frames.items()} == rows
print(schema.explain())
print("Drawn row counts:", rows)
print("random_priors: drew small structures, mechanisms, row counts and then data")
