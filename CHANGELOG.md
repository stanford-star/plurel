# Changelog

Changes to PluRel's public API, newest first. **Breaking** marks a change that needs a migration,
given beside it; a change that moves seeded draws says so and updates `test/fingerprints.json`
(see [COMPATIBILITY.md](COMPATIBILITY.md)). Every PR that breaks the API or moves draws adds a line
here.

## v2, unreleased

PluRel v2 is under active development toward a v2-alpha release.

- **Moves draws**: Fourier edges, MLP edges after their first layer and Minkowski distances
  other than p = 2 compute in single precision, from the centers' mean and with angles wrapped
  to a turn first, so a custom activation of an MLP's hidden layers receives float32 values; a
  nearest edge with p of at least 1 finds its center with a k-d tree. Tall tables generate
  several times faster.
- **Breaking**, **moves draws**: `TablePrior` and `SchemaPrior` group their settings by mechanism
  into nested frozen settings from `plurel.prior`, and an optional mechanism is off when None.
  `TablePrior` holds `dag`, `nodes` (with `spread`), `edges`, `columns`, `categories`, `missing`
  (with `sparse`), `derived`, `simplex`, `groups` and `time` (with `series`, `drift` and
  `seasons`); `SchemaPrior` holds `tables`, `table_prior`, `sizes`, `links`, `affinity`, `bursts`,
  `timed` (with `lags`), `keys`, `self_reference`, `gathers`, `entities`, `aggregates`, `readout`
  and `lives`. The module constants these mechanisms read are settings now, as ranges with
  `fixed=True`, which are not warped, or plain numbers; catalogs, cost caps and names stay
  constants. Migration: `TablePrior(column_count=r)` is
  `TablePrior(columns=ColumnPrior(count=r))`, `SchemaPrior(entity_row_count=r)` is
  `SchemaPrior(sizes=SizePrior(entity=r))`, and so on for each setting, listed in each settings
  class's docstring. Mechanisms once turned off through another knob have their own None:
  grouping, once off with a non-positive `column_binned_share`, is `groups=None`; drift and
  seasons, once off with a non-positive `root_series_share`, are `time=TimePrior(drift=None,
  seasons=None)`; entity effects, once off with `gather_count` at 0, are `entities=None`; and
  sparse tables, once off with a non-positive `column_missing_share`, are
  `missing=MissingPrior(sparse=None)`. A series' volatility follows its level by `nodes.spread`,
  whose None turns that off too, and entity effects shift at least one summing node, as the other
  shifts do. Settings warp in a new order, which moves seeded draws but not the distribution they
  are drawn from.
- **Moves draws** of `TablePrior` and `SchemaPrior`: a node is no wider than the columns that
  read it. `TablePrior` assigns columns to nodes before building them, then narrows each numeric
  node that columns read to at most as many dimensions as columns read it; a concat node wider
  than that sums its parents instead. Nodes no column reads keep their drawn width.
- **Moves draws** of `TablePrior` and `SchemaPrior`: the columns of a missingness block go missing
  together. Each column of a block takes a rate within one logit of the rate its first column
  draws from `column_missing_rate` (`BLOCK_RATE_SPREAD`), so their nested blank rows largely
  overlap, and may fall slightly outside that range; `column_missing_structured_share`
  defaults to `Range(0.6, 1.0)`, up from `Range(0.3, 1.0)`; and one table in fifty is sparse
  (`SPARSE_TABLE_SHARE`), down from one in twenty.
- **Moves draws** of `SchemaPrior`: a column's readout reads a term its sibling columns do not
  share. The term a column adds across a key is a fresh root of the parent, which one drawn
  one-dimensional parent column records at normal scores, weighted as a readout, and which no other
  column reads; a parent without such a column still gives a node that its columns read.
- **Moves draws** of `TablePrior` and `SchemaPrior`: the share of categorical columns varies
  widely by table. `node_categorical_share` defaults to `Range(-0.4, 1.4, shape=(1.0, 2.0))`, was
  `Range(0.0, 0.6)`: skewed low, with mass on tables with no categorical node and on tables
  with only categorical nodes.
- **Moves draws** of `TablePrior` and `SchemaPrior`: missing rates reach mostly empty columns and
  are set per column. `column_missing_rate` defaults to `LogRange(0.01, 0.95)`, up from
  `LogRange(0.01, 0.5)`. Each column of a structured missingness block now cuts the block's shared
  indicator at its own drawn rate, so the blank rows of a block's columns nest instead of
  coinciding; the sparse table's block keeps one rate. `TablePrior.block` is split into
  `indicator` and `cut`.
- **Moves draws** of `TablePrior` and `SchemaPrior`: very heavy tails are an event of some tables.
  A new knob, `column_heavy_share` (default `Range(-1.0, 0.5)`), puts that share of the numeric
  columns on a very heavy-tailed marginal, Cauchy, a lognormal of sigma 2 or a Pareto of shape 2
  (`HEAVY`), and past 0 on none, so a minority of the tables draw them instead of nearly all.
  The default `column_marginals` no longer holds those three.
- **Moves draws** of `TablePrior` and `SchemaPrior` time series: a series spread is multiplicative.
  `TimeSeries(spread=...)` now warps the whole series, trend, cycle, noise and persistent steps,
  as ``expm1(spread * z) / spread`` of its standardized sum with the exponent softly capped at
  ±3.5 (`SERIES_WARP_SPAN`), mapped back through the sum's center and scale, so the spread
  follows every level move, regimes and drift included; spikes are added after the warp.
  `AutoRegressive.sample` and `Regimes.sample` lose their `volatility` argument.
- **Moves draws** in the last bits wherever a node standardizes its signal: `standardize` centers
  twice, so a signal far from zero against its spread comes out at zero mean instead of shifted by
  rounding; a shifted entity vitality had put every creation after the database's events. A key
  whose parents end (`ended`, `returns`) now treats a row that comes before every parent's
  creation like one that comes after every end: it points at none under `unmatched="null"` and
  otherwise raises "no parent of ... is open". `SchemaPrior` draws no longer raise "a row comes
  before any parent it may point at is created".
- **Moves draws** of `TablePrior` and `SchemaPrior`: compositions. A new distribution,
  `Dirichlet`, draws a node's dimensions as shares that sum to one. A new knob,
  `column_simplex_share` (default 0.02), gives that share of the tables a root of two to eight
  Dirichlet shares, at unit scale like any root, recorded on their own scale in columns `part0`,
  `part1` and on, which sum to one per row and are never binned, rank-mapped or blanked; a fifth
  to four fifths of the summing nodes, at least one, read it.
- **Moves draws** of `TablePrior` and `SchemaPrior`: flat columns are rare. The default
  `column_marginals` draws its uniform, U-shaped beta and two-mode marginals at a weight of 0.1
  each instead of 1.0 and 0.7, and its uniform integer count on 18 to 77 becomes a humped one: a
  normal of mean 45 and deviation 15, rounded and clipped to 18 to 90 (`Bounded`).
- **Moves draws** of `SchemaPrior`: observed columns read their parents directly. Two new knobs,
  `readout_share` (default `Range(0.5, 1.0)`) and `readout_weight` (default
  `LogRange(0.5, 2.0)`): that share of the columns that read drawn nodes, in a table with keys to
  other tables, each add a node of their own gathered across a drawn key, a projection of a parent
  node that the parent's columns read, at normal scores, half the time as it is and otherwise
  through a non-decreasing transform, at that weight against the column's own value at normal
  scores; a one-hot column's class scores shift along a drawn direction instead. The gathered term
  reaches the column itself, not only hidden nodes that its sibling columns share.
- **Moves draws** of `TablePrior` and `SchemaPrior`: narrow tables read small DAGs. A new knob,
  `node_column_ratio` (default 1.5), caps a table's drawn `node_count` at that many nodes per
  column, rounded up and no fewer than two, so the few columns of a narrow table share causes
  instead of reading unrelated nodes; None leaves `node_count` alone. `column_count` is now drawn
  before the DAG.
- **Moves draws** of `TablePrior` and `SchemaPrior`: values missing because of the value itself.
  Of the missingness blocks of `column_missing_structured_share`, a share drawn per table from 0
  to one half have their indicator read the block's first column's own latent, along a drawn
  direction plus noise, instead of a drawn node, so the whole block is blank where that column is
  highest or lowest.
- **Moves draws** of `TablePrior` and `SchemaPrior`: point-mass columns. A new knob,
  `column_point_mass_share` (default `Range(-0.3, 0.6)`, so some tables have none), gives that
  share of the numeric columns a point mass at zero, mixed into their drawn marginal at a weight
  of 20% to 95%, the spikes below those of rare events. The two fixed zero-inflated marginals
  leave `column_marginals`.
- **Moves draws** of `TablePrior` and `SchemaPrior`: grouped tables only. Group and clock gains
  scale only the edges into summing nodes that do not read the group root, so a subgroup's or
  the clock's gain no longer scales a group's random effects in place of a slope.
- **Moves draws** of `TablePrior` and `SchemaPrior`: a binned column's category shares are drawn
  from a Dirichlet around Zipf-like shares in a drawn order (was a flat Dirichlet), at a
  concentration of half to five times the categories, so one category leads more often and the
  rest thin out in a heavy tail, each keeping at least about 5% of an even share; the separate
  rare-event draw is unchanged.
- **Moves draws** of `SchemaPrior`: entities arrive and leave. `ForeignKey` gains `ended` and
  `returns`, with `created`: each parent row's end of activity and its chance of being back over
  each span of its own lifetime after it, drawn once per parent row for every key that reads
  them. The shared `Gate` then closes a parent to rows at or after its end, except in the spans
  it is back in, for every link, and a `BurstLink` repeats an earlier row's parent only while it
  is open; a row that no parent with weight is open to raises, or with `unmatched="null"`, as
  the prior's keys set, points at none. `SchemaPrior` gives every
  static table that event tables reference hidden nodes `created`, `ended` and `returns`, read
  from its latents: about 30% to 60% of the rows created before the database's time span and 2%
  to 20% after it, lognormal lifetimes of a median 0.05 to 2 times the span, and return chances
  up to 0.01 to 0.3; its keys from event tables read them and take no inactive share. No column
  records them, and such tables take no self-referential tree key, which orders rows by position,
  not creation. Timed referenced tables keep their recorded time as each row's creation.
- **Moves draws** of `TablePrior` and `SchemaPrior`: table width on a log scale. `column_count`
  defaults to `LogIntegersRange(2, 2000, shape=(2.0, 4.0), fixed=True)` instead of
  `IntegersRange(2, 100)`: most tables have a few to a few dozen columns, and a thin tail reaches
  thousands, wide tables whose columns are projections of a few wide nodes and irrelevant roots.
  A new `Range(fixed=True)` keeps its shape when a prior is warped. `SchemaPrior.table_prior`
  keeps `IntegersRange(2, 100)`. A table drawing more columns than its nodes offer, with no
  numeric node two wide, makes its last node one instead of stopping short.
- `split_timestamps` returns two strictly increasing midnights that leave train, validation and
  test rows each, the pair whose shares of rows at or after them come closest to the requested
  shares; it raises when the timestamped rows fall on fewer than three days. Before, a short
  span or a heavy last day could give both cutoffs the same day. Draws are unchanged; split
  days may move by a day for existing seeds.
- **Moves draws** of `TablePrior` and `SchemaPrior`: grouped tables only. Mechanisms differ by
  group: at each group level, a fifth to four fifths of the edges into summing nodes, at least
  one, are scaled by a gain per group (one plus a normal at the drift gain's 0.2 to 1), so slopes
  vary by group, besides the intercepts per group. Half the grouped tables add a `subgroup`
  column nesting Zipf-like subgroups in each group, more in larger groups, with their own
  intercepts and slopes on top. Group and clock gains share one mechanism: a product node
  `w<node>_<edge>` that collects every gain on an edge. Tables without a `group` column draw as
  before.
- **Moves draws** of `TablePrior` and `SchemaPrior`: noise whose spread follows a level. A new
  `Node(spread=...)`, a one-wide edge reading a node of the table, multiplies each row's noise by
  the exponential of the edge's value, clipped to ±2.5 (default None, as before). The table prior
  gives seven in ten of its numeric nodes that read others a spread along one parent, a log scale
  of 0.5 to 2 per unit. `TimeSeries(spread=...)` (default 0, as before) multiplies the noise's
  innovations by the exponential of `spread` times the standardized trend plus cycle, clipped to
  ±2.5, so persistence is kept; the table prior gives seven in ten of its series a spread of 0.5
  to 2, rising with the level three times in four.
- **Moves draws** of `SchemaPrior.rows`: row counts follow the schema. A table that static
  tables reference has at most each one's rows over a ratio of 1 to 100 drawn per key, so
  lookup tables of tens of rows sit under larger entity tables and more of their rows have
  children. A table keeps at least 10 rows, the base clusters of its HSBM links, and, when a
  burst link times events into it, the fewest `entity_row_count` rows; `entity_row_count` is now
  the most rows of a referenced table. Realized schemas are unchanged.
- **Breaking**: `ForeignKey(created=...)` names a node of the parent holding each row's creation
  time; every drawn link, random, HSBM, affinity or burst, then points each row only at parents
  created at or before its time, through one shared `Gate`, and a row before every parent raises. It
  replaces `BurstLink(created=...)`: move the argument to the key. Links take an optional `gate`.
- **Moves draws** of `SchemaPrior`: referenced tables may carry time. A drawn share of the
  referenced tables (`timed_share`, 0 to 0.5) gets a time column, with every table below them. Keys
  into timed tables are never null, and a row with any takes the latest time of those parents, in
  half the tables, or that time plus a beta-distributed lag of up to a thousandth to all of the
  database's time span, so it points only at rows from no later than itself and a time cut drops
  later parents with their children. Such tables have no drift or time series along their rows, keys
  into timed tables take no burst links, and a table whose rows share their parent's time reads no
  history. Summaries still read static tables only. A `bridge_share` (0 to 1) of the event tables
  with two or more keys hold their keys and time only.
- **Moves draws** of `TablePrior` and `SchemaPrior`: irrelevant columns. A new knob,
  `column_irrelevant_share` (default `Range(-1.5, 0.5)`, so most tables have none), makes
  a share of the `column_count` columns read a fresh root of a drawn `root_noise` that no node,
  key or derived column reads, i.i.d. over the rows; they are binned, coded and rank-mapped like
  any other column, and missing only at random.
- **Moves draws** of `SchemaPrior`: observed columns depend more on related tables, one and two
  keys away.
  - New knob `gather_observed_share` (0.5 to 1): on that share of the keys, gathers and summaries
    read nodes that observed columns read, into nodes that observed columns read.
  - New knob `gather_path_share` (0 to 0.6): that share of the gathered nodes is read two keys up,
    through a hidden copy `via_<key>_<node>` in the table on the way; such a path goes a third
    key up with the same chance.
  - `gather_count` is 1 to 4 (was 0 to 3), `aggregate_share` 0.3 to 1 (was 0 to 1),
    `aggregate_count` 1 to 3 (was 1 to 2), and `TablePrior.key_reader_share` 0.3 to 1 (was 0.1
    to 1).
- **Moves draws** of `TablePrior` and `SchemaPrior`: integer-valued columns. Numeric columns may
  take count marginals (Poisson and negative binomial at means from 1 to about 100, and uniform
  integers), and a new knob, `column_coded_share`, records a share of the binned columns, the
  `group` column among them, as numbers: distinct integer codes in random order, as product ids
  or binned levels are often stored, so their order and spacing carry nothing. New column option:
  `Column(numbered=True)` records a categorical column with number categories in a numeric column.
- **Moves draws** of `TablePrior` and `SchemaPrior`: missingness comes in blocks. Structured
  missing columns join one of one to three blocks per table, each a two-class node cutting an
  indicator node at the block's rate, so a block's columns are blank on the same rows, as sparse
  tables already were; indicators, the sparse one included, may read across keys.
  `column_missing_share` ranges from -5 to 0.6, not 0 to 0.6, so about two tables in three have
  no missing values; `column_missing_rate` from 0.01 to 0.5, log-uniform, not 0.01 to 0.1; and
  `column_missing_structured_share` from 0.3 to 1, not 0 to 1. Prior tables no longer use
  `missing_by`.
- **Moves draws** of `SchemaPrior` and of `TablePrior` with `time=True`: root time series switch
  regimes. Four in five replace their AR(1) noise with `Regimes(levels, scales, rho, switches,
  vol_rho, vol_scale)`, an AR(1) that reverts to the level of its current regime with that
  regime's volatility: 2 to 4 regimes on a Markov chain switching 1 to 10 times over the series,
  volatility rising with the level three times in four and falling otherwise, and half of them
  with a clustered log volatility (calm and turbulent stretches). Each series also adds, with
  probability 0.7 each, 1 to 30 sparse spikes and 1 to 5 sparse level steps: new component
  `Shocks(count, scale, persistent)`, and `TimeSeries(..., shocks=(...))`. A series now moves to
  a raw root `r…` that its node reads together with its season, standardized, so children read
  every series at unit scale with its season in proportion. `Regimes` raises when its log
  volatility's long-run spread passes `LOG_VOLATILITY_SPREAD`, 10, so values stay finite. Tables
  drawn without time draw what they did.
- **Moves draws** of `TablePrior` and `SchemaPrior`: event volume changes over time, and a few
  parents draw most children. `Calendar` gains `growth`, `wander`, `resolution` and `season`, all
  off by default: events arrive as a Cox process whose daily log rate rises by `growth` over the
  range and wanders as a stationary AR(1) drawn per sample, scaled by exp of a `Seasonal`, and
  times round down to `resolution` seconds from `start`. `TablePrior` gains `time_span` (30 days
  to 20 years, one per database in `SchemaPrior`), `time_growth` (-1 to 3), `time_wander` (0.3
  to 2) and `time_resolutions` (unrounded, a minute or, most often, a day); a seasonal event
  table's rate follows its season, scaled to swing its log rate by 0.2 to 1. Every `TablePrior`
  draw moves, as the new knobs are warped. `SchemaPrior.link_popularity` draws Pareto 1 or 1.5
  instead of 2.5.
- **Moves draws** of `TablePrior` and `SchemaPrior` for tables with a time column: event tables
  drift by relations that change strength over time, not by level offsets. Every table with a time
  column, when time series are on, gets the `clock` root (not half of them), and a fifth to four
  fifths of the edges into its summing nodes, at least one if any, are each scaled per dimension
  by a smooth gain of the clock: one plus three slow cosines, a quarter to two cycles over the
  rows, of amplitude 0.2 to 1.0, through a product node `w<node>_<edge>`. The regime and trend
  offsets on the clock are removed. A `TablePrior` table without a time column draws as before.
- **Moves draws** of `SchemaPrior`: event tables follow each entity's own past.
  - New link `BurstLink(child, parent, strength, excitation, memory, on_share, switching, periods,
    popularity, inactive)`: the rows, in the order of their times, are the events of one self-
    exciting (Hawkes) process per parent. A row repeats the parent of a recent row, `excitation`
    offspring per row decaying over `memory` rows, or else picks a parent that is on, by its rate
    node and popularity; each parent switches on and off over spans of rows.
  - New tail `History(key, node, decay)`: a node reads `node` at the rows before it in time that
    point at the same parent, the latest plus `decay` times the one before and so on, zero for a
    parent's first row. It is a cause in declared tables too.
  - New knob `link_burst_share` (0.5 to 1): that share of the keys of event tables whose parent
    has a free root use a `BurstLink` whose rate node reads that root, before affinity is drawn.
  - While `gather_count` allows gathers, every key of an event table shifts a fifth to four
    fifths of its summing nodes by a hidden effect per parent, and makes the table's free numeric
    roots AR(1) over the parent's earlier rows, a shock plus its decayed `History`.
- **Moves draws** of `TablePrior` with a time column and of `SchemaPrior`: event tables are
  seasonal in calendar time. Each table with a time column, when time series are on, draws one
  season: cycles at a random subset of a day, a week, a month and a year, each with one to
  three harmonics and a random phase, and half the time a step on 1 to 12 days of the year; their
  time series and a fifth to four fifths of their summing nodes, at least one, read it at each
  row's time along their own direction, unstandardized on a node that read nothing else. New
  distribution part `Seasonal(periods, scales, phases, holidays, holiday_scale)` with
  `values(seconds)` and `peak`, drawn by `TablePrior.season(rng)`; new edge
  `SeasonEdge(parent, season, direction)`. Tables without a time column are unchanged.
- **Moves draws** of `TablePrior` and `SchemaPrior`: rare events and imbalanced categories. While
  the class or bin count can draw two, four categorical nodes and binned columns in ten take two
  levels outright, so about half are binary; a categorical node's bias, Zipf-like log shares in a
  drawn order plus the old normal jitter, is scaled by its temperature, so one class tends to lead
  and no class is starved at a low temperature; three binned columns in a hundred, among those
  without missingness, are rare events, one category holding 95% to 99.9% of the rows; and one
  binned column in a hundred, not ten, has 200 to 2,000 categories. `node_class_count` and
  `column_bin_count` must start at two.
- **Moves draws** of `TablePrior` and `SchemaPrior`: heavy and flat tails, and columns derived
  from other columns, as real tables hold amounts with extreme values, flat or two-mode scores,
  the same measure recorded twice, and quantities per another.
  - `column_marginals` adds Cauchy, a lognormal of sigma 2, two separated normal modes and a
    U-shaped beta.
  - New knob `column_derived_share`, from -0.3 to 0.6 and required below 1: the share of a
    table's numeric columns, copies included, that get a derived column `d0`, `d1` and on, so a
    table can now hold well over `column_count` columns. A third are rank copies, the column's
    latent plus 1% to 30% noise, on its marginal; a third such copies on a drawn marginal; and
    a third a `Derived` ratio of the column over a copy of a numeric column on a positive
    marginal, whose values are at least 0.5.
- **Moves draws** of `TablePrior` and `SchemaPrior`: a new edge family, `fitted`, as Mitra's and
  TabICL's priors fit trees to random functions. It grows 1 to 16 trees as extremely randomized
  trees grow, on 16 to 512 standard-normal points labeled by a drawn matrix, MLP, GP or quadratic
  edge, 2 to 9 levels deep, so each tree is a piecewise approximation of a smooth function that
  splits where the inputs lie. New edge: `ForestEdge(parent, features, thresholds, values)`,
  binary trees in a flat layout.
- **Moves draws** of `TablePrior` and `SchemaPrior`: `node_noise_std` ranges from 0.001 to 2.0,
  not 0.5, so a numeric node, missingness indicators included, keeps 20% to nearly all of its
  variance from its parents, not 80% or more, and fewer columns are near-deterministic.
- Linux fingerprints are checked and refreshed at releases, not on every pull request: exact
  bytes on Linux hold per release, on macOS per commit (see COMPATIBILITY.md).
- **Moves draws** of `SchemaPrior`: affinity keys of event tables follow time. The child's
  affinity node of an event table reads a `clock` root, each row's place in time (the drifting
  table's own, or a new one), besides its drawn root, so the parents its rows pick change over time
  by the parents' latents: each parent gets an activity curve that its columns predict.
- **Moves draws** of `SchemaPrior`: keys link rows by latent compatibility. New link
  `AffinityLink(child, parent, strength, popularity, inactive)`: each child row picks a parent with
  log-odds `strength` times the dot product of its `child` node and the parent's `parent` node over
  the root of their width, plus the parent's log popularity, as RDB-PFN's prior attaches rows, so a
  key carries the signal of both nodes; links that read nodes follow the new `NodeLink` protocol.
  `SchemaPrior` gains `link_affinity_share` (0.3 to 1) and
  `link_affinity_strength` (1 to 4): on that share of the keys, a node reading a drawn root of the
  child (no time series) is matched to one reading a drawn root of the parent; those roots and
  nodes read nothing across keys, so a link never closes a cycle, while other tables may still
  read them.
- **Moves draws** of `TablePrior` and `SchemaPrior`: event tables drift. Half of the tables with a
  time column, when time series are on, get a `clock` root holding each row's place in time; a
  fifth to four fifths of their summing nodes, at least one, are shifted per period of time (2 to
  12 periods, a `QuantileEdge` on the clock) and along a trend in time, so later rows follow
  shifted mechanisms.
- **Moves draws** of `TablePrior` and `SchemaPrior`: grouped tables. One table in four gets a group
  root `g` and a `group` column recording 5 to 500 groups of Zipf-like sizes; a fifth to four
  fifths of its summing nodes are shifted by a random effect per group and dimension (a
  `QuantileEdge` on `g`, coded exactly as the column codes it), so rows of a group share effects
  that a model meets only partly in another group.
- **Moves draws** of `TablePrior` and `SchemaPrior`: column transforms from NVIDIA Kumo Tabular's
  prior, as plurel column options. `column_marginals` gains coarse `Grid` marginals of 2 to 8
  evenly spaced levels; one binned column in ten has 200 to 2,000 categories of Zipf-like shares;
  and one table in twenty is sparse, with half to four fifths of its columns observed in the same
  1% to 10% of the rows, those where one drawn indicator node is lowest. New distribution: `Grid(levels, step)`.
- **Moves draws** of `TablePrior` and `SchemaPrior`: binned columns feed their bins back, as NVIDIA
  Kumo Tabular's converters do. Three times in four, the first binned column of a node with
  children moves its source into a hidden node, and a `QuantileEdge` on that node gives the
  children each row's bin, coded exactly as the column codes it, as its index, a center along a
  drawn direction, or a random function of that center, instead of the node itself.
  `SchemaPrior` wires keys only into drawn nodes and missingness indicators, so those hidden
  helpers keep coding the column.
- **Moves draws** of `TablePrior` and `SchemaPrior`: how nodes pass values on, from NVIDIA Kumo
  Tabular's prior. Each numeric node multiplies its value by power-law `gains` per dimension at
  unit total energy and by a `scale` from 0.1 to 10, so its dimensions reach its children unevenly.
  A source node at least two wide is a `Ball` (uniform in the unit ball) one time in four, and
  normal or uniform draws mixed across dimensions by a fixed matrix (`Correlated`) one time in four.
  `Node` gains `gains` and `scale`, defaulting to no change; a distribution with `sample_rows`
  draws a node's dimensions jointly.
- **Moves draws** of `TablePrior` and `SchemaPrior`: four edge families from NVIDIA Kumo Tabular's
  prior. `cluster` is a `SoftClusterEdge`, a soft assignment to drawn centers mixed by Kumo
  weights; `discretize` maps the nearest of up to 255 centers, under a drawn p-norm, to a value
  row; `gp` is a `FourierEdge` with Kumo's heavy-tailed radial or per-coordinate spectrum and 256
  features; `product` is a `ProductEdge`, the product of two edges of other families. `NearestEdge`
  gains `values` and `p`, defaulting to one-hot over centers under the 2-norm as before.
- **Moves draws** of `TablePrior` and `SchemaPrior`: weights and activations from NVIDIA Kumo
  Tabular's prior. Each matrix or MLP edge draws its weights from one of `plurel.weights.SAMPLERS`:
  Gaussian, power-law, low-rank singular values, kernel between anchor points, or an activation of
  one of those, each output's weights at unit norm. MLP hidden
  layers draw a named activation or, one time in three, a `Power` (signed or rectified, exponent
  0.1 to 10). New named transforms: `bump`, `unit`, `sign`, `round`, `modulo`, `logabs`, and the
  per-row `softmax`, `argmax` and `rank`; declared tables keep drawing what they did.
- **Moves draws** of `TablePrior` and `SchemaPrior`: a categorical node maps its scores to normal
  quantiles by rank (`Node(normal_scores=True)`) before its bias and noise, instead of
  standardizing them, so a few outlying rows can no longer pin every other row to one class and
  leave its column constant. `normal_scores` defaults to off.
- **Moves draws** of `TablePrior` and `SchemaPrior`: wider tables whose columns predict each other.
  `TablePrior` draws 2 to 100 columns over 2 to 32 nodes up to 8 wide. A numeric column of a node
  at least two wide reads a random projection of the whole node plus `column_noise_std` noise, so
  its columns are correlated and none copies another; past the slots the nodes offer, columns
  project drawn nodes that wide. A categorical node with parents samples its class at a
  `node_class_temperature` (0.2 to 1) instead of 1. `TreeEdge(standardize=True)` splits its
  batch-standardized input, and the prior's tree edges set it, so their split points no longer
  miss an input of another scale. MLP edges reach 127 wide, tree edges
  128 trees of depth up to 7, binned columns 50 categories, and the binned share runs past 0 and 1
  so some tables bin no column or every one. A quadratic edge reads at most 20 distinct drawn
  inputs, through `QuadraticEdge(inputs=...)`.
- Fixes from the review before merging into `main`:
  - **Breaking:** a table without a time column may not hold a key into a table with one, since a
    time cut would leave its rows pointing at dropped events; give it a `time_column`.
  - **Breaking:** categorical levels are strings, as a saved database needs; write `("1", "2")`
    for `(1, 2)`.
  - **Moves draws** of `TablePrior` and `SchemaPrior`: a table has at most one column per slot
    its nodes offer, so no column copies another; structured missingness blanks at its rate,
    by a numeric indicator node, instead of above it. A time series whose autocorrelation is too
    small to divide by is its noise, instead of non-finite (seed 1355 of `SchemaPrior`).
  - **Moves draws** where a column has a range by level and blanks: blanks no longer change the
    values left.
  - **Moves draws** of ranged causes written out of order: a mapping's ranges draw in the order
    of their keys, so the order they are written in no longer matters.
  - Negating a shaped `Range` mirrors its shape; a `TablePrior` whose families that fit any
    widths all weigh zero raises when built; a `Derived` function giving other than one value
    per row raises a `ValueError`; `realize` handles a key with given positions into a counted
    table; `missing_by` may name a one-dimensional `Hidden` node.

- **Moves draws** of `SchemaPrior`: it warps its table prior once per database, and each table
  warps around that, since warping a warped `Range` now centres the new preference on a draw from
  the old one. Databases differ more as wholes, in their mechanism mix, missingness and kinds,
  while their tables stay related. Hand-authored schemas and a default `TablePrior` alone draw as
  before; a prior given a shaped `Range` now warps around that shape instead of discarding it.
- **Moves draws** of realized schemas with a real table of more than 4096 rows: realizing
  calibrates on a random 4096 of them, its real children keeping the rows that point at kept
  parents, instead of drawing the whole database. Realizing 1M real customers falls from about 7 s
  to 0.04 s. Other schemas draw as before; the fingerprints do not move.
- **#150** The two steps are named in docs, docstrings and errors: `realize` makes a generator, its
  seed the mechanism seed; `sample` draws a dataset of it, its seed the data seed. Three domain
  recipes in `examples/generation`.
- **#146** `Counts(least=...)` floors each parent's count. An empty real parent leaves children
  with null keys instead of raising.
- **#141** `write_database` saves a static database without split timestamps; one with events
  still needs them.
- **#140** **Breaking:** `nullable` now controls only random missingness. A key that matches or is
  unique and should leave rows without a parent pointing at nothing adds `unmatched="null"`; before,
  any `nullable` rate did that too. `Table.from_frame` takes `name`, `doc`, `target`, `sources` and
  `docs`; `Derived(..., columns={parameter: column})` reads any column name.
- **#139** **Breaking for internal callers:** draws run in `plurel.draw.Run`; `Schema.resolve`,
  `Schema.link`, `Schema.propagate` and `Schema.observe` are gone. The public API is unchanged.
- **#133** Public types are checked by pyright (`Table` takes `Mapping[str, Entry]`); CI runs lint,
  types, tests on Linux and macOS, the README and a clean wheel install.
- **#131** `realize(seed, rows=...)` sets the calibration draw's sizes; calibration is skipped when
  nothing is fit, and counted and unique keys get feasible sizes. `Recorded` reads in `prefer` and
  `counts` are checked when the schema is built.
- **#122** `describe()` and `explain()` on tables and schemas.
- **#121** The README states what a draw repeats and what depends on its size.
- **#120** `ForeignKey(unique=...)` draws keys without repeating a parent, alone or per group;
  `Counts(most=...)` caps each parent's count.
- **#119** `ForeignKey(match=..., prefer=..., counts=Counts(...))` choose parents by their columns
  and set a table's size from per-parent counts. **Breaking for internal callers:** `Schema.links`
  is gone and `propagate` returns the draw's state.
- **#118** `Recorded(...)` reads what a column records, in its units, as a cause, across a key or
  in a `Summary`; a `Timestamp` without a span is its causes in epoch seconds, after a recorded
  time. Bare names still read latents and existing draws were unchanged.
- **#117** `write_database` publishes atomically: the path holds a complete dataset or none.
- **#116** **Moves draws:** a table draws by its name, else its key, so a named table draws the
  same in any schema. Tables sharing a name raise. Derived columns may read derived columns, and a
  target must be a recorded column.

Earlier v2 work, the redesign around one node type and the table declarations, is in the commit
history up to #87; the v1 generator is at the `v1.1.0` and `v1.0.0` tags.
