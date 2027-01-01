# CIC-IDS2017

One week of recorded traffic, 3 to 7 July 2017, with attacks from Tuesday to Friday. This page documents what
`src/gnnid/acquisition/cic_ids2017.py` reads (NFR-12). That an importer exists does not decide which dataset the project
uses.

## Files

Both archives were made from the same recording. Unpack them into the same folder, outside this repository:

| Archive | Used for | Terms |
|---|---|---|
| [GenIDS-CIC17](https://zenodo.org/records/21435638), MD5 `3fbf2daa59ebedb0ffa15259a0504777` | The flows, made with NFStream | CC BY 4.0 |
| [CICIDS2017 improved](https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html) | The names of the attacks, corrected by other researchers | The page names none. We cite Liu et al., IEEE CNS 2022 |

The authors of the recording ask for a citation of Sharafaldin et al., ICISSP 2018.

This command reads everything, checks it and shows the flows per class and label. It stores nothing:

```
uv run python -m gnnid.main import FOLDER
```

## Features

| Ours | In the file |
|---|---|
| `start_us`, `end_us` | `bidirectional_first_seen_ms` and `bidirectional_last_seen_ms`, whole milliseconds in UTC |
| `fwd_packets`, `fwd_bytes`, `bwd_packets`, `bwd_bytes` | `src2dst_packets`, `src2dst_bytes`, `dst2src_packets`, `dst2src_bytes`. Headers count as bytes |

NFStream ended a record after 5 seconds, so a long connection has many records, and in a later one the server can be the
source. The importer finds the connections and the source with the rules in `docs/flow-tables.md`. It does not join the
records. The labels of the first archive are not used, because they call many flows of attacks benign.

## Classes

The second archive has no IPv6 flows and no flows of a single packet. Such records usually get `no name` and count as
benign, even if an attacker sent them. It also gives protocol 0 to everything except TCP, UDP and ICMP, and the importer
takes that into account when it looks for a name.

| Name in the dataset | Our class | Reason, if another class is possible |
|---|---|---|
| `BENIGN` | benign | |
| `FTP-Patator`, `SSH-Patator` | brute force | |
| `DoS Hulk`, `DoS GoldenEye`, `DoS Slowloris`, `DoS Slowhttptest`, `DDoS` | DoS or DDoS | |
| `Portscan` | reconnaissance | |
| `Infiltration - Portscan` | reconnaissance | It is a port scan. Most of it starts from a host inside the network, but that does not change what the flows do |
| `Infiltration` | infiltration | |
| `Web Attack - Brute Force` | web attack | It guesses passwords too, but on a page of a website, together with the other two web attacks |
| `Web Attack - XSS`, `Web Attack - SQL Injection` | web attack | |
| `Botnet` | botnet | |
| `Heartbleed` | unknown | It reads the memory of a server. That is no flood, although it was recorded on the day of the DoS attacks |

Any of these names can end in `- Attempted`: the attacker sent the flow, but it had no effect. It keeps the class of the
attack. The authors allow this and advise to call such flows benign when in doubt, so the choice can still change. Another
name stops the import.
