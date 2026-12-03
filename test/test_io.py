import errno
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from relbench.base import Database
from relbench.base import Table as RelbenchTable
from relbench.base.table import is_time_sorted
from relbench.manifest import DatasetManifest

import plurel.io as plurel_io
from plurel import (
    Categorical,
    Exponential,
    ForeignKey,
    LogIntegersRange,
    LogRange,
    Normal,
    Numeric,
    PrimaryKey,
    Schema,
    SchemaPrior,
    Table,
    TablePrior,
    Uniform,
)
from plurel.columns import DEFAULT_CALENDAR, Column
from plurel.distributions import Gumbel
from plurel.graph import Foreign, LinearEdge, Node
from plurel.io import create_database, read_database, split_timestamps, write_database
from plurel.links import HSBMLink, TreeLink
from plurel.prior import SizePrior, TimePrior

ROWS = {"customers": 40, "orders": 300}


def customers(key=True):
    return Table(
        {
            **({"customer_id": PrimaryKey()} if key else {}),
            "segment": Column(
                Node(bias=(0.0, 0.0, 0.0), onehot=True, noise=Gumbel()), categories=("a", "b", "c")
            ),
            "spend": Column(Node()),
        }
    )


def orders(key=True, time_column="when"):
    return Table(
        {
            **({"order_id": PrimaryKey()} if key else {}),
            "when": Column(Node(), "timestamp", marginal=DEFAULT_CALENDAR),
            "amount": Column(Node((LinearEdge("when"),), noise=Normal(std=0.5))),
            "value": Column(Node(LinearEdge(Foreign("customer_id", "spend")), noise=None)),
            "customer_id": ForeignKey("customers", HSBMLink((2,), (2,)), nullable=0.1, fill=0.0),
        },
        time_column=time_column,
    )


@pytest.fixture
def schema():
    return Schema({"customers": customers(), "orders": orders()})


def test_a_key_may_be_named_self_over_a_temporal_parent():
    parent = Table(
        {"id": PrimaryKey(), "t": Column(Node(), "timestamp", marginal=DEFAULT_CALENDAR)},
        time_column="t",
    )
    child = Table(
        {
            "self": ForeignKey("parent"),
            "t": Column(Node(), "timestamp", marginal=DEFAULT_CALENDAR),
            "x": Column(Node()),
        },
        time_column="t",
    )
    schema = Schema({"parent": parent, "child": child})
    frames = schema.sample({"parent": 10, "child": 40}, seed=0)
    db = create_database(schema, frames)
    assert db.table_dict["child"].df["self"].between(0, 9).all()


def test_tables_declare_their_keys_and_time():
    assert orders().pkey_column == "order_id" and orders().time_column == "when"
    assert orders(key=False, time_column=None).pkey_column is None
    with pytest.raises(ValueError, match="timestamp"):
        orders(time_column="amount")
    with pytest.raises(ValueError, match="timestamp"):
        orders(time_column="nothing")
    with pytest.raises(ValueError, match="one key"):
        Table({"x": Node(), "a": PrimaryKey(), "b": PrimaryKey()})


def test_database_wraps_sampled_tables_with_relbench_metadata(schema):
    frames = schema.sample(ROWS, seed=0)
    assert list(frames["orders"]) == ["order_id", "when", "amount", "value", "customer_id"]
    db = create_database(schema, frames)
    assert set(db.table_dict) == set(ROWS)
    customer_table, order_table = db.table_dict["customers"], db.table_dict["orders"]
    assert customer_table.pkey_col == "customer_id" and customer_table.time_col is None
    assert customer_table.fkey_col_to_pkey_table == {}
    assert order_table.pkey_col == "order_id" and order_table.time_col == "when"
    assert order_table.fkey_col_to_pkey_table == {"customer_id": "customers"}
    np.testing.assert_array_equal(customer_table.df["customer_id"], np.arange(ROWS["customers"]))
    linked = order_table.df["customer_id"].dropna().astype(int)
    assert linked.isin(customer_table.df["customer_id"]).all()
    assert order_table.df["customer_id"].isna().any()
    assert db.min_timestamp == order_table.df["when"].min()
    assert db.max_timestamp == order_table.df["when"].max()
    expected = frames["orders"].sort_values("when", kind="stable").reset_index(drop=True)
    expected["order_id"] = np.arange(len(expected))
    pd.testing.assert_frame_equal(order_table.df, expected)
    events = Schema({"customers": customers(), "orders": orders(key=False)})
    event_table = create_database(events, events.sample(ROWS, seed=0)).table_dict["orders"]
    assert event_table.pkey_col is None and "order_id" not in event_table.df
    unkeyed = Schema({"customers": customers(key=False), "orders": orders()})
    with pytest.raises(ValueError, match="primary key"):
        create_database(unkeyed, unkeyed.sample(ROWS, seed=0))
    with pytest.raises(ValueError):
        create_database(schema, {"customers": frames["customers"]})
    with pytest.raises(ValueError, match="lacks"):
        create_database(schema, {**frames, "orders": frames["orders"].drop(columns="order_id")})
    with pytest.raises(ValueError, match="datetime"):
        create_database(schema, {**frames, "orders": frames["orders"].assign(when=0.0)})


def test_write_and_read_round_trip(schema, tmp_path):
    db = create_database(schema, schema.sample(ROWS, seed=0))
    split = db.min_timestamp + (db.max_timestamp - db.min_timestamp) * 0.7
    path = write_database(
        db,
        tmp_path / "synthetic",
        name="synthetic",
        val_timestamp=split,
        test_timestamp=db.max_timestamp,
    )
    assert (path / "manifest.yaml").exists()
    assert {p.name for p in (path / "db").iterdir()} == {"customers.parquet", "orders.parquet"}
    loaded = read_database(path)
    for name, table in db.table_dict.items():
        again = loaded.table_dict[name]
        assert (again.pkey_col, again.time_col) == (table.pkey_col, table.time_col)
        assert again.fkey_col_to_pkey_table == table.fkey_col_to_pkey_table
        pd.testing.assert_frame_equal(again.df, table.df, check_categorical=False)
    order_keys = loaded.table_dict["orders"].df["customer_id"]
    assert order_keys.isna().sum() == db.table_dict["orders"].df["customer_id"].isna().sum()
    with pytest.raises(FileExistsError):
        write_database(
            db, path, name="synthetic", val_timestamp=split, test_timestamp=db.max_timestamp
        )
    smaller = create_database(schema, schema.sample({"customers": 40, "orders": 100}, seed=1))
    (path / "db" / "stale.parquet").touch()
    write_database(
        smaller,
        path,
        name="synthetic",
        val_timestamp=split,
        test_timestamp=db.max_timestamp,
        overwrite=True,
    )
    assert {p.name for p in (path / "db").iterdir()} == {"customers.parquet", "orders.parquet"}
    assert len(read_database(path).table_dict["orders"].df) == 100
    with pytest.raises(ValueError, match="val_timestamp"):
        write_database(
            db, tmp_path / "other", name="x", val_timestamp=db.max_timestamp, test_timestamp=split
        )
    shuffled = db.table_dict["orders"].df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    unordered = Database({"orders": RelbenchTable(shuffled, {}, "order_id", "when")})
    with pytest.raises(ValueError, match="time order"):
        write_database(
            unordered, tmp_path / "bad", name="x", val_timestamp=split, test_timestamp=split
        )


@pytest.fixture
def written(schema, tmp_path):
    db = create_database(schema, schema.sample(ROWS, seed=0))
    split = db.max_timestamp
    path = write_database(db, tmp_path / "out", name="x", val_timestamp=split, test_timestamp=split)
    smaller = create_database(schema, schema.sample({"customers": 40, "orders": 100}, seed=1))
    return path, smaller, split


def kept_previous(path):
    assert len(read_database(path).table_dict["orders"].df) == ROWS["orders"]
    assert [p.name for p in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize(
    "failing, error",
    [
        ("orders table", OSError),
        ("manifest", OSError),
        ("publish rename", OSError),
        ("interrupted rename", KeyboardInterrupt),
    ],
)
def test_a_failed_overwrite_keeps_the_previous_dataset(written, failing, error, monkeypatch):
    path, smaller, split = written
    to_parquet, rename = pd.DataFrame.to_parquet, Path.rename

    def table_fails(frame, target, **kwargs):
        if Path(target).name == "orders.parquet":
            raise OSError("disk full")
        to_parquet(frame, target, **kwargs)

    def manifest_fails(manifest, target):
        raise OSError("disk full")

    def publish_fails(source, target):
        if source.name.endswith(".staging"):
            raise OSError(errno.EIO, "io error")
        return rename(source, target)

    def publish_interrupted(source, target):
        if source.name.endswith(".staging"):
            raise KeyboardInterrupt
        return rename(source, target)

    patch = {"orders table": (pd.DataFrame, "to_parquet", table_fails)}
    patch["manifest"] = (DatasetManifest, "save", manifest_fails)
    patch["publish rename"] = (Path, "rename", publish_fails)
    patch["interrupted rename"] = (Path, "rename", publish_interrupted)
    monkeypatch.setattr(*patch[failing])
    with pytest.raises(error) as raised:
        write_database(
            smaller, path, name="x", val_timestamp=split, test_timestamp=split, overwrite=True
        )
    assert raised.type is error
    monkeypatch.undo()
    kept_previous(path)


def test_a_symlinked_path_is_written_where_it_points(written):
    path, smaller, split = written
    (path.parent / "cache").mkdir()
    link = path.parent / "cache" / "shop"
    link.symlink_to(path, target_is_directory=True)
    returned = write_database(
        smaller, link, name="x", val_timestamp=split, test_timestamp=split, overwrite=True
    )
    assert returned == link and link.is_symlink() and link.resolve() == path.resolve()
    assert len(read_database(path).table_dict["orders"].df) == 100
    assert [p.name for p in (path.parent / "cache").iterdir()] == ["shop"]
    assert sorted(p.name for p in path.parent.iterdir()) == ["cache", "out"]


def test_a_filesystem_root_is_refused(written):
    _, smaller, split = written
    with pytest.raises(ValueError, match="filesystem root"):
        write_database(smaller, "/", name="x", val_timestamp=split, test_timestamp=split)


def test_a_writer_that_loses_the_race_raises_and_leaves_the_winner(written, monkeypatch):
    path, smaller, split = written
    original = plurel_io.stage
    target = path.with_name("fresh")

    def rival_publishes_first(db, staging, *args):
        original(db, staging, *args)
        monkeypatch.setattr(plurel_io, "stage", original)
        write_database(smaller, target, name="x", val_timestamp=split, test_timestamp=split)

    monkeypatch.setattr(plurel_io, "stage", rival_publishes_first)
    with pytest.raises(FileExistsError, match="another writer"):
        write_database(smaller, target, name="x", val_timestamp=split, test_timestamp=split)
    assert len(read_database(target).table_dict["orders"].df) == 100
    assert sorted(p.name for p in path.parent.iterdir()) == ["fresh", "out"]


def test_only_a_dataset_or_an_empty_directory_is_replaced(written):
    path, smaller, split = written
    (path.parent / "empty").mkdir()
    write_database(
        smaller, path.parent / "empty", name="x", val_timestamp=split, test_timestamp=split
    )
    assert len(read_database(path.parent / "empty").table_dict["orders"].df) == 100
    (path.parent / "notes").mkdir()
    (path.parent / "notes" / "keep.txt").write_text("mine")
    for target in [path.parent / "notes", path.parent / "notes" / "keep.txt"]:
        with pytest.raises(FileExistsError, match="no dataset"):
            write_database(
                smaller, target, name="x", val_timestamp=split, test_timestamp=split, overwrite=True
            )
    assert (path.parent / "notes" / "keep.txt").read_text() == "mine"


def test_a_home_path_is_expanded(schema, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    db = create_database(schema, schema.sample(ROWS, seed=0))
    split = db.max_timestamp
    write_database(db, "~/made/here", name="x", val_timestamp=split, test_timestamp=split)
    assert (tmp_path / "made" / "here" / "manifest.yaml").exists() and not (tmp_path / "~").exists()
    assert set(read_database("~/made/here").table_dict) == set(db.table_dict)


def test_database_puts_temporal_tables_in_time_order_with_keys_as_positions():
    seconds = Uniform(DEFAULT_CALENDAR.start.timestamp(), DEFAULT_CALENDAR.end.timestamp())
    customers = Table(
        {
            "id": PrimaryKey(),
            "signup": Column(Node(noise=seconds), "timestamp"),
            "value": Column(Node()),
        },
        time_column="signup",
    )
    orders = Table(
        {
            "id": PrimaryKey(),
            "customer_id": ForeignKey("customers"),
            "signup": Node(LinearEdge(Foreign("customer_id", "signup")), noise=None),
            "when": Column(
                Node((LinearEdge("signup"),), noise=Exponential(3600.0)), "timestamp", missing=0.1
            ),
            "value": Column(Node(LinearEdge(Foreign("customer_id", "value")), noise=None)),
            "amount": Column(Node((LinearEdge("value"),), noise=Normal(std=0.1))),
        },
        time_column="when",
    )
    employees = Table(
        {
            "id": PrimaryKey(),
            "joined": Column(Node(), "timestamp", marginal=DEFAULT_CALENDAR),
            "level": Column(Node()),
            "manager_level": Column(Node(LinearEdge(Foreign("manager_id", "level")), noise=None)),
            "manager_id": ForeignKey("employees", TreeLink(roots=0.2), fill=0.0),
        },
        time_column="joined",
    )
    schema = Schema({"customers": customers, "orders": orders, "employees": employees})
    rows = {"customers": 100, "orders": 1000, "employees": 80}
    frames = schema.sample(rows, seed=0)
    assert not frames["customers"]["signup"].is_monotonic_increasing
    tables = {name: table.df for name, table in create_database(schema, frames).table_dict.items()}
    for name, scm in schema.tables.items():
        assert is_time_sorted(tables[name][scm.time_column])
        np.testing.assert_array_equal(tables[name]["id"], np.arange(rows[name]))
    keys = tables["orders"]["customer_id"].to_numpy(dtype=int)
    when = tables["orders"]["when"]
    known = when.notna().to_numpy()
    assert 0 < (~known).sum() and known[: known.sum()].all()
    signup = tables["customers"]["signup"].to_numpy()[keys]
    assert (when.to_numpy()[known] >= signup[known]).all()
    np.testing.assert_array_equal(
        tables["orders"]["value"], tables["customers"]["value"].to_numpy()[keys]
    )
    manager = tables["employees"]["manager_id"]
    roots = manager.isna().to_numpy()
    bosses = manager.to_numpy(dtype=float, na_value=-1).astype(int)
    level = tables["employees"]["level"].to_numpy()
    np.testing.assert_array_equal(
        tables["employees"]["manager_level"].to_numpy()[~roots], level[bosses[~roots]]
    )
    current = bosses
    for _ in range(rows["employees"]):
        current = np.where(current >= 0, bosses[current], -1)
    assert (current == -1).all()


def test_split_timestamps_follow_the_pooled_time_columns(schema):
    db = create_database(schema, schema.sample(ROWS, seed=0))
    val, test = split_timestamps(db, 0.2, 0.1)
    when = db.table_dict["orders"].df["when"]
    assert val < test and val == val.normalize() and test == test.normalize()
    assert abs((when < val).mean() - 0.7) < 0.02
    assert abs((when < test).mean() - 0.9) < 0.02
    with pytest.raises(ValueError, match="timestamped"):
        split_timestamps(Database({"customers": db.table_dict["customers"]}))
    for bad in ((0.0, 0.1), (0.5, 0.5), (-0.1, 0.2), (float("nan"), 0.1)):
        with pytest.raises(ValueError, match="share"):
            split_timestamps(db, *bad)


def _days(*counts: int) -> Database:
    when = pd.Series(
        np.repeat(pd.date_range("2024-01-01 06:00", periods=len(counts), freq="D"), counts)
    )
    return Database({"e": RelbenchTable(pd.DataFrame({"t": when}), {}, None, "t")})


def _split_sizes(db: Database, val: pd.Timestamp, test: pd.Timestamp) -> list[int]:
    when = pd.concat(
        [table.df[table.time_col] for table in db.table_dict.values() if table.time_col]
    )
    return [(when < val).sum(), ((when >= val) & (when < test)).sum(), (when >= test).sum()]


def test_split_days_stay_apart_when_the_shares_fall_on_one_day():
    for counts, expected in (
        ((50, 30, 20), [50, 30, 20]),
        ((80, 1, 19), [80, 1, 19]),
        ((10, 10, 10, 70), [20, 10, 70]),
        ((5, 90, 5), [5, 90, 5]),
        ((40, 40, 10, 5, 5), [80, 10, 10]),
    ):
        db = _days(*counts)
        val, test = split_timestamps(db)
        assert val < test and val == val.normalize()
        assert _split_sizes(db, val, test) == expected
    with pytest.raises(ValueError, match="three days"):
        split_timestamps(_days(60, 40))


def test_prior_databases_split_into_three_nonempty_parts():
    prior = SchemaPrior(
        sizes=SizePrior(activity=LogIntegersRange(500, 1_000)),
        table_prior=TablePrior(time=TimePrior(span=LogRange(30.0, 120.0))),
    )
    for seed in range(20):
        schema = prior.realize(seed)
        db = create_database(schema, schema.sample(prior.rows(schema, seed), seed=seed))
        val, test = split_timestamps(db)
        assert val < test and min(_split_sizes(db, val, test)) > 0


def test_importing_plurel_leaves_relbench_unloaded_until_a_database_function_is_asked_for():
    code = (
        "import sys, plurel\n"
        "assert 'relbench' not in sys.modules\n"
        "assert callable(plurel.create_database) and 'relbench' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_static_database_saves_and_loads_without_a_split(tmp_path):
    schema = Schema(
        {
            "people": Table(
                {
                    "id": PrimaryKey(),
                    "age": Numeric(Uniform(18, 80)),
                    "tier": Categorical(("a", "b")),
                }
            ),
            "visits": Table({"person_id": ForeignKey("people"), "value": Numeric()}),
        }
    )
    db = create_database(schema, schema.sample({"people": 10, "visits": 50}, seed=0))
    path = write_database(db, tmp_path / "static", name="static")
    manifest = DatasetManifest.load(path / "manifest.yaml")
    assert (manifest.val_timestamp, manifest.test_timestamp) == ("NaT", "NaT")
    loaded = read_database(path)
    assert set(loaded.table_dict) == {"people", "visits"}
    for name, table in db.table_dict.items():
        back = loaded.table_dict[name]
        pd.testing.assert_frame_equal(back.df, table.df)
        assert (back.pkey_col, back.time_col) == (table.pkey_col, table.time_col)
        assert back.fkey_col_to_pkey_table == table.fkey_col_to_pkey_table
    with pytest.raises(FileExistsError, match="overwrite=True"):
        write_database(db, path, name="static")
    with pytest.raises(ValueError, match="both val_timestamp and test_timestamp, or neither"):
        write_database(db, tmp_path / "half", name="half", val_timestamp=pd.Timestamp("2020"))
    events = create_database(
        schema_with_events(), schema_with_events().sample({"c": 5, "o": 40}, seed=0)
    )
    with pytest.raises(ValueError, match=r"tables \['o'\] hold events"):
        write_database(events, tmp_path / "events", name="events")
    assert not (tmp_path / "events").exists()


def schema_with_events():
    return Schema(
        {
            "c": Table({"id": PrimaryKey()}),
            "o": Table(
                {
                    "c_id": ForeignKey("c"),
                    "t": Column(Node(), "timestamp", marginal=DEFAULT_CALENDAR),
                },
                time_column="t",
            ),
        }
    )


def test_the_manifest_records_split_days_as_dates_and_other_times_in_full(schema, tmp_path):
    db = create_database(schema, schema.sample(ROWS, seed=0))
    val, test = split_timestamps(db)
    path = write_database(db, tmp_path / "days", name="x", val_timestamp=val, test_timestamp=test)
    manifest = yaml.safe_load((path / "manifest.yaml").read_text())
    assert manifest["val_timestamp"] == val.date().isoformat()
    assert manifest["test_timestamp"] == test.date().isoformat()
    later = test + pd.Timedelta(hours=9, minutes=30)
    path = write_database(db, tmp_path / "times", name="x", val_timestamp=val, test_timestamp=later)
    manifest = yaml.safe_load((path / "manifest.yaml").read_text())
    assert pd.Timestamp(manifest["test_timestamp"]) == later
