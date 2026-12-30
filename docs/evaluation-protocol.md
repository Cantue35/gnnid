# Evaluation protocol

How models are compared here. In public flow datasets the address of a host often gives the label away, and even a
model that never sees an address can learn which host is the attacked server. These rules exist to notice that, and
to avoid mistakes that published work has made. Where a rule can be a check, it is one.

## Words

- **Window:** a fixed length of time, 60 seconds by default, counted from 1 January 1970 UTC. A flow belongs to the
  window in which it starts. One window becomes one graph.
- **Part:** training, validation or test.
- **Campaign:** one attack from its first to its last flow, as the dataset names it.
- **Block:** a stretch of whole windows around one campaign, or around several that overlap in time. Blocks do not
  overlap and together cover the whole recording. The border between two blocks lies in the middle of the quiet time
  between their campaigns. Benign flows belong to the block in which they start.
- **Split manifest:** the file that fixes which windows belong to which part. Every model reads it.

## Two splits for two questions

| Split | Question | How |
|---|---|---|
| Known attacks | Does a model recognise more of an attack it has seen? | Each block is cut in time: training, then validation, then test |
| Held-out campaigns | Does a model notice an attack it has never seen? | Whole blocks go to one part. All campaigns of the same class are held out together |

They have separate manifests and separate tables. In the second split, training may contain days that come after
the test, and the results must say so. There the model answers only "attack or benign", because it cannot name a
class it never saw.

## Rules

| Id | Rule |
|---|---|
| E1 | **Split by time, never at random.** Inside a block, training comes before validation and validation before test. The manifest records the hash of the data, the cuts, the counts per part and class, and a hash of the flow ids. Results with different splits never share a table. Only held-out campaigns may break the order, and only between blocks |
| E2 | **Cuts lie on window borders**, with at least one empty window wherever two different parts meet. A flow that starts in one part and is still running when the next part begins is dropped, because its totals were measured partly during the next part. The manifest records how many were dropped, per class and part |
| E3 | **Exact duplicates are removed before the split.** Exact means equal in every column of the source, times and label included. Rows that differ only in their times stay, because repeating is normal for an attack. The manifest counts the removed rows, and the test flows that have such a near-duplicate in training |
| E4 | **Training never sees validation or test flows**, neither in graphs nor in host statistics, numbering of hosts or scaling. If every later flow changes, all training inputs stay the same to the last byte |
| E5 | **Labels never reach the graph builder or the features.** They live in their own table and are joined afterwards by flow id |
| E6 | **Features come from an allow-list.** Addresses build the graph and are never values. Addresses, ports, timestamps, TTL, TCP window size, DNS id and application name are excluded. A column that is on neither list stops the import |
| E7 | **Lookup rules stand beside every model:** the majority class, the address pair, the TTL pair where the dataset has it, and the best single column. Without them, a score means little |
| E8 | **Effects are separated by variants,** see below |
| E9 | **Renaming all hosts consistently changes nothing** in any output |
| E10 | **Metrics:** precision, recall, F1 and number of flows per class; macro-F1 over all classes, and over the classes that occur in both training and test; PR-AUC; ROC-AUC; Matthews correlation; rate and number of false alarms; the confusion matrix. Accuracy is never the headline. A metric that is undefined is empty with a reason, never 0. Every metric can be recalculated from the stored predictions |
| E11 | **Thresholds and settings are chosen on validation data** |
| E12 | **At least five seeds,** the same for all models, with mean and standard deviation. Two models are compared with a paired bootstrap over the test windows. If its interval contains zero, the result is "no clear difference". For held-out campaigns there is one result per campaign, because more seeds do not add attacks |
| E13 | **Equal tuning:** the same number of trials and the same selection metric for every model |
| E14 | **Inference time includes building the graph,** on named hardware, with warm-up and repeats. Checks never test an absolute time |
| E15 | **Attacks unseen in training get their own split and table.** Settings are chosen on another held-out campaign than the one in the test. Reported are average precision, and the recall at a threshold set for 1 % false alarms on benign validation flows, next to the rate of false alarms that was really reached |
| E16 | **No reported number is typed by hand.** Every run writes one file with its settings, seeds, hashes, commit, hardware, duration and metrics. Tables are generated from these files. Only runs of a commit on `main` without local changes enter a table; all others are exploratory |
| E17 | **Failed and discarded runs stay on record** |

## Variants

Models get information in steps, so that a difference has one possible cause. All comparisons are reported, whatever
they show.

| Variant | Flow features | Statistics of the two hosts | Messages between hosts |
|---|---|---|---|
| a. Trees on flows | yes | no | no |
| b. Trees with host statistics | yes | yes, for as many steps as the graph model looks | no |
| c. Graph model | yes | yes | yes |
| d. Graph model without edges | yes | yes | no |
| e. Graph model with random hosts | yes | recalculated for the random hosts | between random hosts |
| f. Trees with window totals | yes | no, only totals of the whole window | no |

- **c against b** shows what learned messages add to the same information in a table; **c against d** shows what the
  messages add inside the same model.
- In **e**, both ends of every flow get a random host. Randomising only one end leaves the statistics of the other
  intact. Variant b is repeated on the same random hosts.
- **d** and **e** are trained again. Changing only the test data would measure how a model reacts to a surprise.
- Host statistics are calculated inside one window from all its flows, because detection happens after the recording.

## Changing this protocol

The protocol decides what our results mean. Change it in a pull request of its own that gives the reason, and before
the runs it affects, not after seeing them.
