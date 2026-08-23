import numpy as np
import pytest

from ctp.config import RAW_DIR
from ctp.data import chemsense


pytestmark = pytest.mark.skipif(
    not (RAW_DIR / chemsense.CHEMSENSE_DIRNAME).is_dir(),
    reason="chemsense traces not downloaded; run `make data`",
)


def test_wine_classes_are_the_seven_alphabetical_varieties():
    assert chemsense.WINE_CLASSES == (
        "AmaroneValpolicella",
        "BarberaDAlba2017",
        "Barolo2014",
        "PalazzoDellaTorre",
        "PasseggiandInVigna",
        "Profasio2014",
        "Valpolicella2018",
    )
    assert list(chemsense.WINE_CLASSES) == sorted(chemsense.WINE_CLASSES)


def test_load_traces_returns_one_matrix_per_sample():
    X, y, sample_ids = chemsense.load_traces()

    assert X.shape == (68, 80, 15)
    assert X.dtype == np.float64
    assert y.shape == (68,)
    assert len(sample_ids) == 68


def test_every_class_is_present_with_its_measured_count():
    _, y, _ = chemsense.load_traces()

    counts = {name: int((y == name).sum()) for name in chemsense.WINE_CLASSES}
    assert counts == {
        "AmaroneValpolicella": 9,
        "BarberaDAlba2017": 10,
        "Barolo2014": 9,
        "PalazzoDellaTorre": 10,
        "PasseggiandInVigna": 10,
        "Profasio2014": 10,
        "Valpolicella2018": 10,
    }
    assert sum(counts.values()) == 68


def test_traces_carry_no_missing_values():
    # A NaN here would propagate silently through GAF encoding into the images.
    X, _, _ = chemsense.load_traces()

    assert not np.isnan(X).any()


def test_the_time_column_is_dropped_not_kept_as_a_channel():
    # `Time [s]` is 1..80 in every file, identical everywhere, so it carries no
    # information. If it leaked in as a 16th channel it would be a constant-ish
    # ramp the model could not use but the GAF would happily encode.
    X, _, _ = chemsense.load_traces()

    assert X.shape[2] == len(chemsense.CHANNELS) == 15
    assert "Time [s]" not in chemsense.CHANNELS


def test_loading_is_deterministic_in_sample_order():
    first = chemsense.load_traces()
    second = chemsense.load_traces()

    assert first[2] == second[2]
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_label_encoding_round_trips():
    names = ["Barolo2014", "AmaroneValpolicella", "Valpolicella2018"]

    codes = chemsense.encode_wine_labels(names)

    assert codes.tolist() == [2, 0, 6]
    assert chemsense.decode_wine_labels(codes).tolist() == names


def test_missing_directory_raises_a_message_naming_the_fix():
    with pytest.raises(FileNotFoundError, match="make data"):
        chemsense.load_traces(raw_dir=RAW_DIR / "definitely-not-here")
