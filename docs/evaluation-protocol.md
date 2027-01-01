# Evaluation protocol

How models are compared here. In public flow datasets the address of a host often gives the label away, and even a
model that never sees an address can learn which host is the attacked server. These rules exist to notice that, and
to avoid mistakes that published work has made. Where a rule can be a check, it is one.

## Words

- **Window:** a fixed length of time, 60 seconds by default, counted from 1 January 1970 UTC. A flow belongs to the
  window in which it starts. One window becomes one graph.
- **Part:** training, validation or test.
- **Scored flow:** a flow whose class is known well enough to learn from it and to test on it. That is nearly every
  flow. The others are described below.
- **Campaign:** one episode of an attack, from its first to its last scored flow. If the attack returns after a break of 30
  minutes or more, that is a new campaign, even if the dataset calls both the same. `docs/flow-tables.md` says how an
  importer finds the breaks.
- **Block:** a stretch of whole windows around one campaign, or around several that share a window. Blocks do not
  overlap and together cover the whole recording. The border between two blocks lies in the middle of the quiet
  windows between their campaigns; with an odd number, the middle window goes to the later block. Benign flows belong
  to the block in which they start.
- **Split manifest:** the file that fixes which windows belong to which part. Every model reads it.

## Two splits for two questions

| Split | Question | How |
|---|---|---|
| Known attacks | Does a model recognise more of an attack it has seen? | Each block is cut in time: training, then validation, then test. The cuts fall at 70 % and 85 % of the attack flows of the block, so every part gets some of its attack |
| Held-out campaigns | Does a model notice an attack it has never seen? | Whole blocks go to one part. All campaigns of the same class are held out together |

They have separate manifests and separate tables. In both, training contains traffic recorded after some of the test
flows, from later blocks, and the results must say so. In the second split the model answers only "attack or benign",
because it cannot name a class it never saw.

A block is cut only if each part keeps an attack after all drops, and if every campaign in its test is also in its
training. Otherwise the whole block goes to training, and the manifest names its campaigns as not tested. If no block
can be cut, there is no split.

## Flows that are not scored

For some flows the right answer is open: the attacker sent them, but the attack had no effect, or the dataset has no
name for them. They are **not scored**. `docs/flow-tables.md` says which flows these are.

- They stay in the graphs. They also count in the statistics of hosts and windows and in the scaling, because the traffic
  was there, and because all three never see a label.
- They never count in the training of a model or of a lookup rule, in the choice of a setting or a threshold, or in a
  metric.
- They belong to no campaign. So they begin no block, make none longer, and do not move the cuts.
- They keep the class of their attack. **If an attack is held out, every window with such flows of this attack leaves the
  other parts as a whole,** before hosts are counted and features are scaled. In these windows, the hosts of the attack
  also have benign flows. A model that trains on them learns that this behaviour is benign, and then misses the attack in
  the test for a reason that has nothing to do with the model. This holds for the attack in validation as for the one in
  the test.
- A flow without a name belongs to no attack, so no window leaves because of it. The split for known attacks loses no
  window either, because there the model may see every attack.
- This has a price: scored flows of other attacks leave with these windows. The manifest counts the windows, and the
  scored flows in them per class. Its counts of kept and dropped flows are of scored flows only. `kept_not_scored` counts
  the others that are kept.
- The results show how many of these flows each class has in the test, and which share of them each model calls an attack.
  That is extra information and no score, because neither answer is wrong.

## Rules

| Id | Rule |
|---|---|
| E1 | **Split by time, never at random.** Inside a block, training comes before validation and validation before test. The manifest records the hash of the data, the cuts, the counts per part and class, and a hash of where every flow went. Results with different splits never share a table |
| E2 | **Cuts lie on window borders**, with at least one empty window wherever two different parts meet. A flow that starts in one part and is still running when the next part begins is dropped, because its totals were measured partly during the next part. A connection that was cut into several flows counts as one long flow here, so no connection is in two parts. The manifest records how many were dropped, per class and part |
| E3 | **Exact duplicates are removed before the split.** Exact means equal in the label and in every column of the flow table, times included, except `flow_id`, `source_rule` and `connection`. An importer that joins records removes them before, and the page of its dataset says how many. Rows that differ only in their times stay, because repeating is normal for an attack. The manifest counts the removed rows, and the test flows that have such a near-duplicate in training |
| E4 | **Training never sees validation or test flows**, neither in graphs nor in host statistics, numbering of hosts or scaling. If every validation and test flow changes, all training inputs stay the same to the last byte |
| E5 | **Labels never reach the graph builder or the features.** They live in their own table and are joined afterwards by flow id |
| E6 | **Features come from an allow-list.** Addresses build the graph and are never values. Addresses, ports, timestamps, TTL, TCP window size, DNS id and application name are excluded. Counts of them, such as the number of different ports, are allowed where this page defines them. A column that is on neither list stops the import |
| E7 | **Lookup rules stand beside every model:** the majority class, the address pair, either end, the TTL pair where the dataset has it, and the best single column. "Either end" gives a flow the higher attack share of its two addresses. The share of an address counts every training flow that it sent and every one that it received, because an attacker can be the receiver in the next attack. In every lookup, an address or pair that training does not have gets the share of all training flows. Without these rules, a score means little. Every run also records which share of the attack flows in the test has an address whose training flows are mostly attacks, more than half of them. It separates known from new: near 0, training had seen neither end in an attack. Near 1, it had seen the attacker, or only the attacked server |
| E8 | **Effects are separated by variants,** see below |
| E9 | **Renaming all hosts consistently changes nothing** in any output |
| E10 | **Metrics,** over the scored flows: precision, recall, F1 and number of flows per class; macro-F1 over the classes with test flows, and over those that also occur in training; average precision as the area under the precision-recall curve; ROC-AUC; Matthews correlation; rate and number of false alarms; the confusion matrix. Accuracy is never the headline. A metric that is undefined is empty with a reason, never 0. Every metric can be recalculated from the stored predictions |
| E11 | **Thresholds and settings are chosen on validation data** |
| E12 | **At least five seeds,** the same for all models, with mean and standard deviation. Two models are compared with a paired bootstrap, see "Comparing two models" below. If its 95 % interval contains zero, the result is "no clear difference". For held-out campaigns there is one result per campaign, because more seeds do not add attacks |
| E13 | **Equal tuning:** the same number of trials and the same selection metric for every model |
| E14 | **Inference time includes building the graph,** on named hardware, with warm-up and repeats. Checks never test an absolute time |
| E15 | **Attacks unseen in training get their own split and table.** Settings are chosen on another held-out campaign than the one in the test. Reported are average precision, and the recall at a threshold set for 1 % false alarms on benign validation flows, next to the rate of false alarms that was really reached |
| E16 | **No reported number is typed by hand.** Every run writes one file with its settings, seeds, hashes, commit, hardware, duration and metrics. Tables are generated from these files. Only runs of a commit on `main` without local changes enter a table; all others are exploratory. Files in `results/` do not count as local changes. Runs with other libraries or another number of threads never share a table |
| E17 | **Failed and discarded runs stay on record** |

## Variants

Models get information in steps, so that a difference has one possible cause. All comparisons are reported, whatever
they show.

| Variant | Model | Flow features | Statistics of the two hosts | Messages between hosts |
|---|---|---|---|---|
| a | trees | yes | no | no |
| b | trees | yes | yes | no |
| c | graph | yes | yes | yes |
| d | graph, without edges | yes | yes | no |
| e | graph, with random hosts | yes | of the random hosts | between random hosts |
| f | trees | yes | no, only totals of the whole window | no |

- **c against d** has one cause: the messages. **b against a** shows what host statistics add to the same model.
- **c against b** decides which model to use. Its cause is mixed, because the kind of model changes too; **d against
  b** shows how much of the difference comes from that.
- b, c and d get the same statistics, for as many steps in the graph as c passes messages. The statistics below are one
  step. A second step, the hosts around the two hosts, has to be defined here before c is compared with b.
- In **e**, both ends of every flow get a host drawn evenly from the hosts active in the window. Randomising only one
  end leaves the statistics of the other intact. Variant b is repeated on the same random hosts.
- **d** and **e** are trained again. Changing only the test data would measure how a model reacts to a surprise.

### Statistics of a host, and totals of a window

They are calculated inside one window, from all its flows that the split keeps, also the one that is being
classified, because detection happens after the recording. Every host has these numbers twice: once over the flows in
which it is the source, and once over those in which it is the destination.

| Number | Meaning |
|---|---|
| `flows` | Number of flows |
| `peers` | Number of different hosts at the other end |
| `ports` | Number of different destination ports. The port itself is never shown |
| `unanswered` | Share of the flows in which the destination sent no packet |
| `mean_...` | The average of each flow feature, one number per feature, before any scaling |

- If a host has no flow in a role, all its numbers in that role are 0.
- A flow from a host to itself counts in both roles, and the host is its own peer.
- Variant b adds the numbers of the source and those of the destination to each flow.
- Variant f adds the same numbers over all flows of the window together. Instead of `peers` it has `sources` and
  `destinations`, the number of different hosts in each role.

## Comparing two models

`uv run python -m gnnid.main compare` calculates it from the stored predictions (E12):

1. Average the attack score of each flow over the seeds. So the metric is average precision for both splits: a score can be
   averaged, the name of a class cannot.
2. Put the test windows that have a scored flow in order of time and cut them into stretches of 10. The last one can be
   shorter. Single windows would not do, because neighbouring windows of one attack are alike.
3. Draw as many stretches as there are, with replacement. Calculate the difference of the two models on the flows drawn,
   the same ones for both. A draw without attacks or without benign flows is repeated.
4. Do this 1,000 times. The interval goes from 2.5 % to 97.5 % of the differences. The interval decides which model is
   ahead, also in the rare case that the difference on all flows lies outside it.
5. **With fewer than 6 stretches with attacks there is no verdict.** If one model is ahead in all of 5 stretches, chance
   alone does that in 2 of 2⁵ cases, more than 5 %. With one to three of them, the interval is also far too narrow.

The interval says what other windows of the same traffic could have changed. It says nothing about other seeds, other
attacks or other networks.

**The interval is a little too narrow.** With two equally good models, `tests/evaluation/equal_models.py` finds zero in fewer
than 95 % of the intervals, above all if few stretches have attacks or if neighbouring windows are alike. So an interval that
ends close to zero is weak evidence.

## Runs that are not used

A run that failed, did not finish or was discarded stays on record (E17). Its file is in a folder `unused` next to the other
runs, with the reason. It never enters a table. The results page lists it with the reason and without a score.

**A run is discarded for a mistake in its code, its data or its settings, never for its result.** No table accepts a set of
runs with a gap or with two commits. So the whole set is discarded, and all of it is run again with the same seeds.

## Changing this protocol

The protocol decides what our results mean. Change it in a pull request of its own that gives the reason, and before
the runs it affects, not after seeing them.
