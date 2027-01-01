# Flow tables

Every flow source delivers the same tables, and everything else in the system starts from them. They are defined
and checked in `src/gnnid/acquisition/tables.py`.

## Flows

| Column | Meaning |
|---|---|
| `flow_id` | Name of the source file and the row number in it, such as `synthetic:42`. If a flow was joined from several rows, it is the first of them in time. The first row after the header is number 0. If the file comes from an archive, its name is the path in the archive, and the folders are separated by `/` on every system. It is given before anything is removed, so it always leads back to the original row |
| `start_us`, `end_us` | Time of the first and last packet, in microseconds since 1 January 1970 UTC. Milliseconds are multiplied by 1,000 and nothing is added, so a short flow can have a duration of 0 |
| `src_addr`, `src_port` | The source. A protocol without ports, such as ICMP, gets port 0, and so does a flow whose ports the file does not give |
| `dst_addr`, `dst_port` | The destination |
| `protocol` | IP protocol number; TCP is 6 and UDP is 17 |
| `source_rule` | How the source was determined, see below |
| `connection` | Number of the connection this flow belongs to. Tools cut long connections into records, and the rules below decide which records belong together. After joining, a connection of more than 120 seconds can be several flows. The number itself means nothing |
| `duration_us` | `end_us` minus `start_us` |
| `fwd_packets`, `fwd_bytes` | Sent by the source. Bytes are those that the file gives. Some tools count headers and others do not, so the documentation of the dataset says which |
| `bwd_packets`, `bwd_bytes` | Sent by the destination. Zero packets mean that it did not answer in this flow |

The last five are the features. All other columns say which flow it is, or who sent it and when. They build windows
and graphs, and never become inputs of a model themselves. What a model may see of them are counts, such as the number of
different ports of a host. `docs/evaluation-protocol.md` defines each of them. A new column has to be put on one of the two
lists. An unknown column in these tables stops the import. Columns of the source file that no rule needs are left out.

`FlowData.files` names every file that the tables were made from, with its hash. That includes files from which only the
labels come: with other labels it is another dataset.

## Source and destination

**The source is the side that opened the connection.** Tools do not always deliver this. They often cut a long
connection into several records and call the sender of the first packet *in the record* the source, so in a later
record the server can appear as the source. An importer therefore goes through the records in order of time, and of row number if two start together. For each
record it uses the first line that applies, turns the record round if needed (addresses, ports, and all forward and
backward values), and notes the rule in `source_rule`:

| Order | Applies to | The source is | `source_rule` |
|---|---|---|---|
| 1 | TCP with a SYN packet | the side that sent SYN without ACK, or received SYN with ACK | `syn` |
| 2 | TCP and UDP, if an earlier record of the same protocol, with the same addresses and ports in either direction, ended at most 2 minutes before | the source of that record | the rule of that record |
| 3 | TCP, and UDP records in which both sides sent packets, if exactly one port is below 1024 | the side with the higher port | `port` |
| 4 | everything else | the side that sent the first packet of the record | `first_packet` |

If a file only counts, for each side, the packets with SYN and those with ACK: the SYN of a side had ACK if all packets of
that side have ACK. Otherwise it counts as a SYN without ACK. If both sides sent the same kind, the source is the side
that sent the first packet, and `source_rule` is still `syn`.

If the second line applies, the record belongs to the connection of that earlier record. Otherwise it begins a new
connection. So every record with a SYN begins one, even if the SYN only repeats an earlier one, because a flood that uses
its ports again looks the same. To keep the rule simple, this also holds for a SYN with ACK that comes late. UDP has no SYN
that would show a new connection, so a UDP flood that repeats its ports can count as a few long connections. Every record
of a protocol other than TCP and UDP is a connection of its own.

Exact duplicates (E3) belong to the same connection. If an importer gave them different numbers, the split makes these
connections one.

## Joining records

A **record** is a row of the source file, a **flow** is a row of our table. Some tools end a record after a few seconds,
others after two minutes. That changes the duration, the number of flows of a host, the share without an answer, and how
much a long connection counts. So that datasets can be compared, an importer joins the records, with `join_records` in
`src/gnnid/acquisition/joining.py`:

- **One flow for each stretch of 120 seconds of a connection,** counted from the start of its first record. A record
  belongs to the stretch in which it starts, and it is never cut. So a flow can be longer than 120 seconds, by less than one record.
- Packets and bytes are added up. The flow lasts from the first start to the last end.
- `flow_id` is that of the first record. All flows of a connection keep its number, so they stay in one part (E2).
- The label is decided for each record first, see below. If the records of a flow have different ones, the flow gets that
  of an attack rather than a benign one, then a scored one rather than one without a score, then the earliest.
- The packets of equal records would count twice, so `join_records` refuses records that are exact duplicates (E3) or
  differ only in the label. If a source file has equal rows, its importer keeps the one with the lowest number, before it
  looks for connections.

Protocols other than TCP and UDP have one record in each connection, so nothing is joined there. If a source file already
has whole flows, cut at 120 seconds or so, its importer does not need this step.

## Labels

| Column | Meaning |
|---|---|
| `flow_id` | As above |
| `label` | The name in the dataset, unchanged. `no name` if the rules below find none |
| `attack_class` | One of our classes, see `docs/requirements.md` |
| `is_scored` | Whether the flow counts in training and in the metrics, see `docs/evaluation-protocol.md` |
| `campaign` | The episode of an attack this flow belongs to. Every scored attack flow has one, and no other flow |

A dataset often gives one label to an attack that stops and comes back later. **After a break, a new campaign begins.
A break means that no scored flow with this label starts for 30 minutes or more.** `name_episodes` in
`src/gnnid/acquisition/episodes.py` finds the breaks and gives each campaign a name of its own, such as `portscan-1` and
`portscan-2`. If both had the same name, the split would treat everything between them, other attacks too, as part of one
long attack. So `FlowData` refuses a campaign with a break.

**If the names are in another file than the flows,** a record gets the name of a row in that file. A row fits if it has
the same protocol, the same addresses and ports in either direction, and was running at the same time. A gap of up to 2
milliseconds is allowed, because two tools never agree exactly. If several rows fit, take an attack rather than a benign
row, then the row that shares the most time with the record or, if none shares any, the nearest one. If no row fits, take
the name of the record before it in the same connection. If there is no such record, the label is `no name`.

**Which class a name gets** is written on a page of its own for each dataset, such as `docs/cic-ids2017.md`
(NFR-12). It gives the reason for every name that fits two classes, or only `unknown`. Two rules hold for all datasets:

- An attack that had no effect, such as `DoS Hulk - Attempted`, gets the class of the attack, because the attacker sent
  it. It is not scored.
- A flow with `no name` is `benign`, because nothing calls it an attack. It is not scored either, because nothing calls it
  benign.

Labels are in their own table, so that code that builds graphs and features never receives them.

## Split

`assign_parts` in `src/gnnid/graph/split.py` makes this table from the flows and a split manifest. Flows that the
split drops are not in it.

| Column | Meaning |
|---|---|
| `flow_id` | As above |
| `window` | Number of the window in which the flow starts, counted from 1970 |
| `block` | Number of the block, from 0 in order of time |
| `part` | `training`, `validation` or `test` |
