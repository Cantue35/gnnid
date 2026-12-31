# Flow tables

Every flow source delivers the same tables, and everything else in the system starts from them. They are defined
and checked in `src/gnnid/acquisition/tables.py`.

## Flows

| Column | Meaning |
|---|---|
| `flow_id` | Name of the source file and the row number in it, such as `synthetic:42`. Folders in the name are separated by `/` on every system. It is given before anything is removed, so it always leads back to the original row. The hash of the file is recorded with it |
| `start_us`, `end_us` | Time of the first and last packet, in microseconds since 1 January 1970 UTC |
| `src_addr`, `src_port` | The source. A protocol without ports, such as ICMP, gets port 0 |
| `dst_addr`, `dst_port` | The destination |
| `protocol` | IP protocol number; TCP is 6 and UDP is 17 |
| `source_rule` | How the source was determined, see below |
| `connection` | Number of the connection this record belongs to. Tools cut long connections into records, and all records of one connection have the same number. The number itself means nothing |
| `duration_us` | `end_us` minus `start_us` |
| `fwd_packets`, `fwd_bytes` | Sent by the source |
| `bwd_packets`, `bwd_bytes` | Sent by the destination. Zero packets mean that it did not answer in this record |

The last five are the features. All other columns say which flow it is, or who sent it and when. They build windows
and graphs, and never become inputs of a model. A new column has to be put on one of the two lists. An unknown column
stops the import.

## Source and destination

**The source is the side that opened the connection.** Tools do not always deliver this. They often cut a long
connection into several records and call the sender of the first packet *in the record* the source, so in a later
record the server can appear as the source. An importer therefore goes through the records in order of time. For each
record it uses the first line that applies, turns the record round if needed (addresses, ports, and all forward and
backward values), and notes the rule in `source_rule`:

| Order | Applies to | The source is | `source_rule` |
|---|---|---|---|
| 1 | TCP with a SYN packet | the side that sent SYN without ACK, or received SYN with ACK | `syn` |
| 2 | TCP and UDP, if an earlier record of the same protocol, with the same addresses and ports in either direction, ended at most 2 minutes before | the source of that record | the rule of that record |
| 3 | TCP, and UDP records in which both sides sent packets, if exactly one port is below 1024 | the side with the higher port | `port` |
| 4 | everything else | the side that sent the first packet of the record | `first_packet` |

If the second line applies, the record belongs to the connection of that earlier record. Otherwise it begins a new
connection. Rows that are equal in every column of the source belong to the same connection. If an importer gave them
different numbers, the split makes these connections one. For TCP, equal addresses and ports alone are not enough,
because a flood uses its ports again within minutes. UDP has no SYN that would show a new connection, so a UDP flood
that repeats its ports can count as a few long connections.

## Labels

| Column | Meaning |
|---|---|
| `flow_id` | As above |
| `label` | The name in the dataset, unchanged |
| `attack_class` | One of our classes, see `docs/requirements.md` |
| `campaign` | The episode of an attack this flow belongs to. Empty for benign flows, and only for them |

A dataset often gives one label to an attack that stops and comes back later. **After a break, a new campaign begins.
A break means that no flow of the attack starts for 30 minutes or more.** An importer sorts the attack flows of each
label by `start_us`, goes through them, and begins a new campaign wherever the next flow starts 30 minutes or more
after the one before. Each campaign gets a name of its own, such as `portscan-1` and `portscan-2`. If both had the same
name, the split would treat everything between them, other attacks too, as part of one long attack.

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
