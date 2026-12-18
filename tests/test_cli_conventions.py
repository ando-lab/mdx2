"""Command-line conventions of mdx2 2.0: --nproc (at most N cores, -1 all available), options removed in 2.0, and
the new defaults of mdx2.scale and mdx2.merge."""

import importlib

import pytest
from loguru import logger

import mdx2.parallel
from mdx2.command_line.import_data import process_plan
from mdx2.parallel import check_nproc, resolve_nproc

COMMANDS = [
    ("import_data", ["x.expt"]),
    ("import_geometry", ["x.expt"]),
    ("find_peaks", ["geom.nxs", "data.nxs", "--count_threshold", "20"]),
    ("mask_peaks", ["geom.nxs", "data.nxs", "peaks.nxs"]),
    ("bin_image_series", ["data.nxs", "5", "10", "10"]),
    ("integrate", ["geom.nxs", "data.nxs"]),
    ("correct", ["geom.nxs", "integrated.nxs"]),
    ("scale", ["corrected.nxs"]),
    ("merge", ["corrected.nxs", "--scale", "scales.nxs"]),
    ("reintegrate", ["geom.nxs", "data.nxs"]),
]


def parse(command, args):
    return importlib.import_module(f"mdx2.command_line.{command}").parse_arguments(args=args)


@pytest.fixture
def eight_cpus(monkeypatch):
    monkeypatch.setattr(mdx2.parallel, "available_cpus", lambda: 8)


def test_resolve_nproc(eight_cpus):
    assert resolve_nproc(-1) == 8
    assert resolve_nproc(4) == 4
    assert resolve_nproc(20) == 8  # at most the CPUs available
    assert resolve_nproc(-1, limit=3) == 3  # e.g. one process per task
    assert resolve_nproc(2, limit=0) == 1
    for bad in (0, -2):
        with pytest.raises(ValueError, match="--nproc must be -1"):
            check_nproc(bad)


@pytest.mark.parametrize("command,args", COMMANDS)
def test_nproc_default_and_check(command, args):
    assert parse(command, args).nproc == -1
    assert parse(command, [*args, "--nproc", "3"]).nproc == 3
    for bad in ("0", "-2"):
        with pytest.raises(SystemExit):
            parse(command, [*args, "--nproc", bad])


def test_import_data_process_plan(eight_cpus):
    assert process_plan(-1, 4, 100) == (2, 4)  # 8 cores: 2 processes x 4 threads
    assert process_plan(32, 4, 100) == (2, 4)  # capped at the 8 available
    assert process_plan(2, 4, 100) == (1, 2)  # fewer cores than threads per process
    assert process_plan(-1, 1, 3) == (3, 1)  # at most one process per batch


@pytest.mark.parametrize(
    "command,args,removed",
    [
        ("find_peaks", COMMANDS[2][1], ["--engine", "reference"]),
        ("integrate", COMMANDS[5][1], ["--engine", "reference"]),
        ("correct", COMMANDS[6][1], ["--engine", "reference"]),
        ("correct", COMMANDS[6][1], ["--nthreads", "4"]),
        ("scale", COMMANDS[7][1], ["--engine", "reference"]),
        ("scale", COMMANDS[7][1], ["--outlier_method", "legacy"]),
        ("merge", COMMANDS[8][1], ["--outlier_method", "legacy"]),
        ("reintegrate", COMMANDS[9][1], ["--engine", "reference"]),
    ],
)
def test_removed_options(command, args, removed):
    with pytest.raises(SystemExit):
        parse(command, [*args, *removed])


def test_map_removed():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("mdx2.command_line.map")


def test_scale_refines_all_models_by_default():
    p = parse("scale", ["corrected.nxs"])
    assert p.scaling.enable and p.offset.enable and p.absorption.enable and p.detector.enable
    p = parse("scale", ["corrected.nxs", "--detector.enable", "False"])
    assert not p.detector.enable and p.absorption.enable


def test_mca2020_deprecated():
    messages = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        p = parse("scale", ["corrected.nxs", "--mca2020", "True"])
    finally:
        logger.remove(sink)
    assert p.scaling.enable and p.offset.enable and p.absorption.enable and p.detector.enable
    assert any("--mca2020 is deprecated" in m for m in messages)


def test_merge_defaults():
    p = parse("merge", COMMANDS[8][1])
    assert p.outlier == 5.0 and p.split == "randomHalf"
    p = parse("merge", [*COMMANDS[8][1], "--outlier", "0", "--split", "none"])
    assert p.outlier == 0.0 and p.split == "none"
    with pytest.raises(SystemExit):
        parse("merge", [*COMMANDS[8][1], "--split", "None"])  # choices are case-sensitive
