import sys
from unittest.mock import patch

import numpy as np
import pytest

from netCDF4 import Dataset, utils


@pytest.mark.parametrize("command", [utils.ncinfo, utils.nc3tonc4, utils.nc4tonc3])
@pytest.mark.parametrize("args", [[], ["--unknown"]])
def test_usage_error(command, args, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [command.__name__, *args])
    with pytest.raises(SystemExit) as exc:
        command()
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.mark.parametrize("command, option", [
    (utils.ncinfo, "--group"),
    (utils.nc3tonc4, "--chunk"),
    (utils.nc4tonc3, "--chunk"),
])
def test_missing_option_value(command, option, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [command.__name__, option])
    with pytest.raises(SystemExit) as exc:
        command()
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.mark.parametrize("command", [utils.nc3tonc4, utils.nc4tonc3])
@pytest.mark.parametrize("args", [["source.nc"], ["source.nc", "dest.nc", "extra.nc"]])
def test_converter_file_count(command, args, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [command.__name__, *args])
    with pytest.raises(SystemExit) as exc:
        command()
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.mark.parametrize("command", [utils.ncinfo, utils.nc3tonc4, utils.nc4tonc3])
@pytest.mark.parametrize("option", ["-h", "--help"])
def test_help(command, option, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [command.__name__, option])
    with pytest.raises(SystemExit) as exc:
        command()
    assert exc.value.code == 0
    output = capsys.readouterr()
    assert "usage:" in output.err
    assert "Error" not in output.out


def test_ncinfo_group_dimension(tmp_path, monkeypatch, capsys):
    filename = str(tmp_path / "groups.nc")
    with Dataset(filename, "w") as dataset:
        dataset.createGroup("g1").createDimension("x", 7)
    monkeypatch.setattr(sys, "argv", ["ncinfo", "-g", "g1", "-d", "x", filename])
    utils.ncinfo()
    assert "name = 'x', size = 7" in capsys.readouterr().out


@pytest.mark.parametrize("chunk", [None, -1, 0, 5])
def test_nc4tonc3_chunk(tmp_path, chunk, monkeypatch):
    source = str(tmp_path / "source.nc")
    destination = str(tmp_path / "destination.nc")
    values = np.arange(25, dtype="i4")
    with Dataset(source, "w", format="NETCDF4_CLASSIC") as dataset:
        dataset.createDimension("record", None)
        dataset.createVariable("values", "i4", ("record",))[:] = values
    args = ["nc4tonc3", "--quiet=1"]
    if chunk is not None:
        args.append("--chunk=%s" % chunk)
    monkeypatch.setattr(sys, "argv", [*args, source, destination])
    with patch.object(utils, "_nc4tonc3", wraps=utils._nc4tonc3) as convert:
        utils.nc4tonc3()
    assert convert.call_args.kwargs["nchunk"] == (10 if chunk is None else chunk)
    with Dataset(destination) as dataset:
        if sys.maxsize > 2**32:
           assert dataset.file_format == "NETCDF3_64BIT_OFFSET"
        else:
           assert dataset.file_format == "NETCDF3_64BIT"
        np.testing.assert_array_equal(dataset.variables["values"][:], values)


@pytest.mark.parametrize("chunk", [-1, 0, 2, 3, 10])
@pytest.mark.parametrize("istart, istop, expected", [
    (3, 7, np.arange(3, 7)),
    (7, 12, np.arange(7, 10)),
    (10, 12, np.arange(0)),
    (0, -1, np.arange(10)),
    (4, -1, np.arange(4, 10)),
])
def test_nc3tonc4_record_range(tmp_path, chunk, istart, istop, expected, monkeypatch):
    source = str(tmp_path / "source.nc")
    destination = str(tmp_path / "destination.nc")
    with Dataset(source, "w", format="NETCDF3_CLASSIC") as dataset:
        dataset.createDimension("record", None)
        dataset.createVariable("values", "i4", ("record",))[:] = np.arange(10)
    monkeypatch.setattr(sys, "argv", [
        "nc3tonc4", "--quiet=1", "--chunk=%s" % chunk,
        "--istart=%s" % istart, "--istop=%s" % istop, source, destination,
    ])
    utils.nc3tonc4()
    with Dataset(destination) as dataset:
        assert len(dataset.dimensions["record"]) == len(expected)
        np.testing.assert_array_equal(dataset.variables["values"][:], expected)


@pytest.mark.parametrize("command, source_format, options", [
    (utils.nc3tonc4, "NETCDF3_CLASSIC", ["--unpackshort=0"]),
    (utils.nc4tonc3, "NETCDF4_CLASSIC", []),
])
@pytest.mark.parametrize("chunk", [0, 2])
def test_converter_preserves_stored_values(command, source_format, options, chunk,
                                           tmp_path, monkeypatch):
    source = str(tmp_path / "source.nc")
    destination = str(tmp_path / "destination.nc")
    values = np.array([1, 2, 3, -1, -9999], dtype="i2")
    with Dataset(source, "w", format=source_format) as dataset:
        dataset.createDimension("record", None)
        var = dataset.createVariable("values", "i2", ("record",), fill_value=-9999)
        var[:] = values
        var.valid_min = np.int16(0)
        var.scale_factor = np.float32(0.001)
        var.add_offset = np.float32(100000)

    monkeypatch.setattr(sys, "argv", [
        command.__name__, "--quiet=1", f"--chunk={chunk}", *options, source, destination,
    ])
    command()
    with Dataset(destination) as dataset:
        var = dataset.variables["values"]
        np.testing.assert_array_equal(var[:].mask, [False, False, False, True, True])
        var.set_auto_maskandscale(False)
        np.testing.assert_array_equal(var[:], values)


@pytest.mark.parametrize("command, source_format", [
    (utils.nc3tonc4, "NETCDF3_CLASSIC"),
    (utils.nc4tonc3, "NETCDF4_CLASSIC"),
])
@pytest.mark.parametrize("encoding, dimensions, values", [
    ("bytes", ("width",), np.frombuffer(b"ABC\x00", dtype="S1")),
    ("ascii", ("record", "width"), np.frombuffer(b"ABC\x00DEFG", dtype="S1").reshape(2, 4)),
])
def test_converter_preserves_characters(command, source_format, encoding, dimensions,
                                       values, tmp_path, monkeypatch):
    source = str(tmp_path / "source.nc")
    destination = str(tmp_path / "destination.nc")
    with Dataset(source, "w", format=source_format) as dataset:
        dataset.createDimension("record", None)
        dataset.createDimension("width", 4)
        var = dataset.createVariable("label", "S1", dimensions)
        var[:] = values
        var._Encoding = encoding

    monkeypatch.setattr(sys, "argv", [
        command.__name__, "--quiet=1", "--chunk=1", source, destination,
    ])
    command()
    with Dataset(destination) as dataset:
        var = dataset.variables["label"]
        assert var._Encoding == encoding
        var.set_auto_chartostring(False)
        var.set_auto_maskandscale(False)
        np.testing.assert_array_equal(var[:], values)


def test_nc3tonc4_unpacks_and_quantizes(tmp_path, monkeypatch):
    source = str(tmp_path / "source.nc")
    destination = str(tmp_path / "destination.nc")
    with Dataset(source, "w", format="NETCDF3_CLASSIC") as dataset:
        dataset.createDimension("x", 3)
        var = dataset.createVariable("temperature", "i2", ("x",), fill_value=-9999)
        var[:] = [1, 7, -9999]
        var.scale_factor = np.float32(0.125)
        var.add_offset = np.float32(10)

    monkeypatch.setattr(sys, "argv", [
        "nc3tonc4", "--quiet=1", "--quantize=temperature=0", source, destination,
    ])
    utils.nc3tonc4()
    with Dataset(destination) as dataset:
        var = dataset.variables["temperature"]
        assert var.dtype == np.dtype("f4")
        np.testing.assert_array_equal(var[:2], [10, 11])
        assert np.ma.is_masked(var[2])
