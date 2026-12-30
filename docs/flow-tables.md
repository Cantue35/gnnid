# Flow tables

Every flow source delivers the same tables, and everything else in the system starts from them. They are defined
and checked in `src/gnnid/acquisition/tables.py`.

## Flows

| Column | Meaning |
|---|---|
| `flow_id` | Name of the source file and the row number in it, such as `synthetic:42`. It is given before anything is removed, so it always leads back to the original row. The hash of the file is recorded with it |
| `start_us`, `end_us` | Time of the first and last packet, in microseconds since 1 January 1970 UTC |
| `src_addr`, `src_port` | The source |
| `dst_addr`, `dst_port` | The destination |
| `protocol` | IP protocol number; TCP is 6 and UDP is 17 |
| `source_rule` | How the source was determined, see below |
| `duration_us` | `end_us` minus `start_us` |
| `fwd_packets`, `fwd_bytes` | Sent by the source |
| `bwd_packets`, `bwd_bytes` | Sent by the destination. Zero packets mean that nobody answered |

The last five are the features. All other columns say which flow it is, or who sent it and when. They build windows
and graphs, and never become inputs of a model. A new column has to be put on one of the two lists. An unknown column
stops the import.

## Source and destination

**The source is the side that opened the connection.** Tools do not always deliver this. They often cut a long
connection into several records and call the sender of the first packet *in the record* the source, so in a later
record the server can appear as the source. An importer therefore uses the first rule that applies, turns the record
round if needed (addresses, ports and all forward and backward values), and writes the rule into `source_rule`:

| Order | `source_rule` | The source is |
|---|---|---|
| 1 | `syn` | the side that sent the first TCP packet with SYN and without ACK |
| 2 | `earlier_record` | the source of the earlier record of the same connection: same protocol, addresses and ports |
| 3 | `port` | the side with a port of 1024 or higher, if the other port is below 1024 |
| 4 | `first_packet` | the side that sent the first packet of the record |

## Labels

| Column | Meaning |
|---|---|
| `flow_id` | As above |
| `label` | The name in the dataset, unchanged |
| `attack_class` | One of our classes, see `docs/requirements.md` |
| `campaign` | The attack this flow belongs to. Empty for benign flows, and only for them |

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
