"""Small files in the format of the two archives, with every result worked out by hand."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from gnnid.acquisition.cic_ids2017 import NAMED_FLOWS, RECORDS, CicIds2017
from gnnid.acquisition.tables import FlowData

START_MS = 1_499_169_600_000  # 4 July 2017, 12:00 UTC
SECOND, MINUTE = 1_000, 60_000
TCP, UDP, ICMP, SCTP = 6, 17, 1, 132

Ends = tuple[str, int, str, int]
Row = dict[str, object]
Load = Callable[..., FlowData]

CLIENT, SERVER = ("192.0.2.1", 50_000), ("198.51.100.1", 443)
FROM_CLIENT, FROM_SERVER = (*CLIENT, *SERVER), (*SERVER, *CLIENT)
SYN = {"src2dst_syn_packets": 1, "src2dst_ack_packets": 2}


def record(ms: int, ends: Ends = FROM_CLIENT, protocol: int = TCP, **changes: object) -> Row:
    """A record of one second in which `src` sent 3 packets and `dst` 2, all with ACK alone."""
    return {
        **dict(zip(("src_ip", "src_port", "dst_ip", "dst_port"), ends, strict=True)),
        "protocol": protocol,
        "bidirectional_first_seen_ms": START_MS + ms,
        "bidirectional_last_seen_ms": START_MS + ms + SECOND,
        "src2dst_packets": 3,
        "src2dst_bytes": 300,
        "dst2src_packets": 2,
        "dst2src_bytes": 200,
        "src2dst_syn_packets": 0,
        "src2dst_ack_packets": 3,
        "dst2src_syn_packets": 0,
        "dst2src_ack_packets": 2,
        "multiclass": "not used",
        **changes,
    }


def named(
    ms: float, label: str, ends: Ends = FROM_CLIENT, protocol: int = TCP, seconds: float = 1
) -> Row:
    """A flow of the second archive."""
    start = pl.Series([int((START_MS + ms) * 1_000)]).cast(pl.Datetime("us"))
    return {
        **dict(zip(("Src IP", "Src Port", "Dst IP", "Dst Port"), ends, strict=True)),
        "Protocol": protocol,
        "Timestamp": start.dt.strftime("%Y-%m-%d %H:%M:%S%.6f").item(),
        "Flow Duration": int(seconds * 1_000_000),
        "Label": label,
    }


@pytest.fixture
def load(tmp_path: Path) -> Load:
    """Writes the files of both archives and imports them. The names are in the last file."""

    def load(records: list[Row], *names: Row) -> FlowData:
        elsewhere = named(0, "BENIGN", ("203.0.113.1", 1, "203.0.113.2", 2))
        (tmp_path / RECORDS).parent.mkdir()
        pl.DataFrame(records).write_csv(tmp_path / RECORDS)
        for file in NAMED_FLOWS:
            rows = [elsewhere, *names] if file == "friday.csv" else [elsewhere]
            pl.DataFrame(rows).write_csv(tmp_path / file)
        return CicIds2017(tmp_path).load()

    return load


def test_a_record_becomes_a_flow_and_every_file_is_recorded(load: Load, tmp_path: Path) -> None:
    data = load([record(5), record(0, protocol=UDP)], named(0, "DDoS"))
    first = data.flows.sort("flow_id").row(0, named=True)
    assert first["flow_id"] == "GenIDS-CIC17/GenIDS-CIC17.csv:0"
    assert first["start_us"] == 1_499_169_600_005_000
    assert first["end_us"] == 1_499_169_601_005_000
    assert first["duration_us"] == 1_000_000
    assert [(file.name, file.rows) for file in data.files] == [
        ("GenIDS-CIC17/GenIDS-CIC17.csv", 2),
        ("monday.csv", 1),
        ("tuesday.csv", 1),
        ("wednesday.csv", 1),
        ("thursday.csv", 1),
        ("friday.csv", 2),
    ]
    for file in data.files:
        assert file.sha256 == hashlib.sha256((tmp_path / file.name).read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("src", "dst", "source"),
    [
        # Packets with SYN and packets with ACK, of the 3 that src and the 2 that dst sent.
        ((1, 2), (1, 2), CLIENT),  # src sent SYN, dst answered with SYN and ACK
        ((1, 2), (0, 2), CLIENT),
        ((0, 3), (1, 2), CLIENT),  # only the answer is in this record
        ((1, 3), (0, 2), SERVER),  # the answer again, but dst received it
        ((0, 3), (1, 1), SERVER),  # src ends an old connection, then dst opens one
        ((1, 3), (1, 1), SERVER),
        ((1, 2), (1, 1), CLIENT),  # both without ACK, so the first packet decides
        ((1, 3), (1, 2), CLIENT),  # both with ACK, the same
    ],
)
def test_the_side_that_sent_syn_without_ack_is_the_source(
    load: Load, src: tuple[int, int], dst: tuple[int, int], source: tuple[str, int]
) -> None:
    flags = {
        "src2dst_syn_packets": src[0],
        "src2dst_ack_packets": src[1],
        "dst2src_syn_packets": dst[0],
        "dst2src_ack_packets": dst[1],
    }
    flow = load([record(0, **flags)]).flows.row(0, named=True)
    assert flow["source_rule"] == "syn"
    assert (flow["src_addr"], flow["src_port"]) == source
    forward, backward = ((3, 300), (2, 200)) if source == CLIENT else ((2, 200), (3, 300))
    assert (flow["fwd_packets"], flow["fwd_bytes"]) == forward
    assert (flow["bwd_packets"], flow["bwd_bytes"]) == backward


@pytest.mark.parametrize(
    ("ends", "protocol", "answer", "expected"),
    [
        (FROM_SERVER, TCP, 0, (*CLIENT, "port")),
        (FROM_SERVER, UDP, 2, (*CLIENT, "port")),
        (FROM_SERVER, UDP, 0, (*SERVER, "first_packet")),  # UDP without an answer
        (("192.0.2.1", 123, "192.0.2.2", 53), UDP, 2, ("192.0.2.1", 123, "first_packet")),
        (("192.0.2.1", 1_024, "192.0.2.2", 2_000), TCP, 2, ("192.0.2.1", 1_024, "first_packet")),
        (("192.0.2.1", 2_000, "192.0.2.2", 1_024), TCP, 2, ("192.0.2.1", 2_000, "first_packet")),
        (("192.0.2.1", 1_023, "192.0.2.2", 2_000), TCP, 2, ("192.0.2.2", 2_000, "port")),
        (("192.0.2.1", 0, "192.0.2.2", 0), ICMP, 2, ("192.0.2.1", 0, "first_packet")),
    ],
)
def test_without_syn_a_single_low_port_or_the_first_packet_tells_the_source(
    load: Load, ends: Ends, protocol: int, answer: int, expected: tuple[str, int, str]
) -> None:
    sent = {f"dst2src_{what}": answer for what in ("packets", "bytes", "ack_packets")}
    flows = load([record(0, ends, protocol, **sent)]).flows
    assert flows.select("src_addr", "src_port", "source_rule").row(0) == expected


def test_later_records_keep_the_source_and_the_number_of_their_connection(load: Load) -> None:
    high = ("192.0.2.1", 50_000, "198.51.100.1", 8_080)
    answer = (*high[2:], *high[:2])
    flows = load(
        [
            record(4 * MINUTE + 2 * SECOND + 1, high),  # 0: 2 minutes and 1 ms after the end of 3
            record(0, high, **SYN),  # 1: begins a connection
            record(5 * MINUTE, answer, **SYN),  # 2: the other side opens a new one
            record(2 * MINUTE + SECOND, answer),  # 3: exactly 2 minutes after the end of 1
            record(3 * MINUTE, answer, UDP),  # 4: another protocol
            record(7 * MINUTE, high),  # 5: after 2
            record(5 * MINUTE, high, UDP),  # 6: after 4
        ]
    ).flows.sort("flow_id")
    number = flows["connection"].to_list()
    assert number[1] == number[3]
    assert number[2] == number[5]
    assert number[4] == number[6]
    assert len(set(number)) == 4
    assert flows["src_port"].to_list() == [50_000, 50_000, 8_080, 50_000, *[8_080] * 3]
    assert flows["source_rule"].to_list() == [
        *["first_packet", "syn", "syn", "syn"],
        *["first_packet", "syn", "first_packet"],
    ]
    assert flows["fwd_packets"].to_list() == [3, 3, 3, 2, 3, 2, 2]


def test_the_records_of_a_connection_become_one_flow(load: Load) -> None:
    names = named(0, "DoS Slowloris - Attempted", seconds=5), named(6 * SECOND, "DoS Slowloris")
    data = load([record(6 * SECOND, FROM_SERVER), record(0, **SYN)], *names)
    (flow,) = data.flows.to_dicts()
    assert (flow["flow_id"], flow["src_port"]) == ("GenIDS-CIC17/GenIDS-CIC17.csv:1", 50_000)
    assert (flow["duration_us"], flow["fwd_packets"], flow["bwd_bytes"]) == (7_000_000, 5, 500)
    assert data.labels.select("label", "campaign").row(0) == ("DoS Slowloris", "DoS Slowloris-1")


def test_of_two_records_that_start_together_the_one_with_the_lower_row_number_is_first(
    load: Load,
) -> None:
    rows = [record(0, **SYN), *(record(0, src2dst_bytes=300 + n) for n in range(1, 20))]
    (flow,) = load(rows).flows.to_dicts()  # a SYN that is not the first begins another connection
    assert (flow["flow_id"], flow["fwd_packets"]) == ("GenIDS-CIC17/GenIDS-CIC17.csv:0", 60)


def test_every_icmp_record_is_a_connection_of_its_own(load: Load) -> None:
    ends = ("192.0.2.1", 0, "192.0.2.2", 0)
    data = load([record(0, ends, ICMP), record(2 * SECOND, ends, ICMP)])
    assert data.flows["connection"].n_unique() == 2


def test_a_record_has_the_name_of_the_flow_that_it_is_a_piece_of(load: Load) -> None:
    data = load(
        [
            # With SYN, each of them begins a connection, so they are not joined.
            record(0, **SYN),  # 1 ms before its flow begins, and recorded in the other direction
            record(10 * SECOND, **SYN),  # a later piece of the same flow
            record(60 * SECOND, **SYN),  # an attack comes before a benign flow with more time
            record(75 * SECOND, **SYN),  # of two attacks, the one that shares more time
            record(90 * SECOND, **SYN),  # ends 2 ms before its flow begins
            record(210 * SECOND),  # the next flow of that connection, ends 3 ms before Botnet
        ],
        named(1, "BENIGN", FROM_SERVER, seconds=60.9),
        named(60.9 * SECOND, "DoS Hulk", seconds=14.5),
        named(75.5 * SECOND, "DoS GoldenEye", seconds=3),
        named(91 * SECOND + 2, "DDoS"),
        named(211 * SECOND + 3, "Botnet"),
        named(0, "Portscan", FROM_CLIENT, UDP, seconds=300),
    )
    expected = ["BENIGN", "BENIGN", "DoS Hulk", "DoS GoldenEye", "DDoS", "DDoS"]
    # The last one is a piece of no flow. It has the name of the record before it.
    assert data.labels.sort("flow_id")["label"].to_list() == expected


def test_a_record_without_a_flow_has_the_name_of_its_connection_or_none(load: Load) -> None:
    records = [record(120 * SECOND), record(0), record(10 * MINUTE)]  # not in order of time
    labels = load(records, named(0, "DoS GoldenEye")).labels.sort("flow_id")
    assert labels.drop("flow_id").rows() == [
        ("DoS GoldenEye", "dos", True, "DoS GoldenEye-1"),
        ("DoS GoldenEye", "dos", True, "DoS GoldenEye-1"),
        ("no name", "benign", False, None),
    ]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("DDoS", "Botnet", "Botnet"),  # the nearer one
        ("DDoS", "BENIGN", "DDoS"),  # an attack, although the other one is nearer
    ],
)
def test_without_time_in_common_an_attack_and_then_the_nearest_flow_wins(
    load: Load, before: str, after: str, expected: str
) -> None:
    ends_2_ms_before, starts_1_ms_after = named(-SECOND - 2, before), named(SECOND + 1, after)
    labels = load([record(0)], ends_2_ms_before, starts_1_ms_after).labels
    assert labels["label"].to_list() == [expected]


def test_the_second_archive_has_no_number_for_rare_protocols(load: Load) -> None:
    labels = load([record(0, protocol=SCTP)], named(0, "Portscan", protocol=0)).labels
    assert labels["label"].to_list() == ["Portscan"]


@pytest.mark.tc("TC-01")
def test_labels_stay_unchanged_and_are_mapped_to_our_classes(load: Load) -> None:
    classes = {
        "BENIGN": "benign",
        "DDoS": "dos",
        "DoS GoldenEye": "dos",
        "DoS Hulk": "dos",
        "DoS Slowhttptest": "dos",
        "DoS Slowloris": "dos",
        "FTP-Patator": "brute_force",
        "SSH-Patator": "brute_force",
        "SSH-Patator - Attempted": "brute_force",
        "Heartbleed": "unknown",
        "Web Attack - Brute Force": "web_attack",
        "Web Attack - SQL Injection": "web_attack",
        "Web Attack - XSS": "web_attack",
        "Portscan": "reconnaissance",
        "Infiltration": "infiltration",
        "Infiltration - Portscan": "reconnaissance",
        "Botnet": "botnet",
    }
    hours = range(0, len(classes) * 60 * MINUTE, 60 * MINUTE)
    names = [named(ms, label) for ms, label in zip(hours, classes, strict=True)]
    labels = load([record(ms) for ms in hours], *names).labels
    assert dict(labels.select("label", "attack_class").iter_rows()) == classes
    assert labels.filter(~pl.col("is_scored"))["label"].to_list() == ["SSH-Patator - Attempted"]


@pytest.mark.tc("TC-02")
def test_a_file_with_an_unknown_label_or_without_a_column_is_refused(
    load: Load, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=r"no class for the labels \['Worm'\]"):
        load([record(0)], named(0, "Worm"))
    pl.DataFrame([record(0)]).drop("src2dst_syn_packets").write_csv(tmp_path / RECORDS)
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="src2dst_syn_packets"):
        CicIds2017(tmp_path).load()
