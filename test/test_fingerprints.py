import json
import os

import fingerprints
import pytest

EVERY_RUN = ("darwin-arm64",)  # other platforms' digests are refreshed and checked at releases


def test_seeded_draws_keep_their_stored_bytes_on_this_platform():
    stored = fingerprints.stored()
    if (
        fingerprints.PLATFORM in stored
        and fingerprints.PLATFORM not in EVERY_RUN
        and not os.environ.get("PLUREL_RELEASE")
    ):
        pytest.skip(f"{fingerprints.PLATFORM}'s digests are checked at releases (PLUREL_RELEASE=1)")
    drawn = fingerprints.draw()
    digests = json.dumps(drawn, sort_keys=True)
    if fingerprints.PLATFORM not in stored:
        reason = (
            f"no fingerprints stored for {fingerprints.PLATFORM}; to add them, put this under that"
            f" key in test/fingerprints.json: {digests}"
        )
        if os.environ.get("CI"):
            pytest.fail(reason)  # CI's platforms are the ones the contract promises
        pytest.skip(reason)
    mine = stored[fingerprints.PLATFORM]
    assert set(drawn) == set(mine), "workloads and stored fingerprints differ: run --update"
    moved = sorted(name for name in drawn if drawn[name] != mine[name])
    assert not moved, (
        f"draws moved on {fingerprints.PLATFORM} for {moved}. If the change means to move them,"
        " run `pixi run fingerprints` (Linux digests are rewritten at the next release), or put"
        f" this under {fingerprints.PLATFORM!r} in test/fingerprints.json, and say so in the PR; COMPATIBILITY.md"
        f" says what that breaks. This platform's digests: {digests}"
    )


def test_a_generator_and_its_draws_are_rebuilt_from_their_seeds():
    rebuilt = {name: generator for name, generator, _ in fingerprints.workloads()}
    for name, generator, rows in fingerprints.workloads():
        again = rebuilt[name]
        assert generator.describe() == again.describe(), name
        first = fingerprints.digest(generator.sample(rows, seed=3))
        assert first == fingerprints.digest(again.sample(rows, seed=3)), name
        assert first != fingerprints.digest(generator.sample(rows, seed=4)), name
