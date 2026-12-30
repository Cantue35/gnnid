# Requirements

What the finished system must do. The ids are used in issues, tests and pull requests, so they never change
meaning. A test that shows a system test case carries its id: `@pytest.mark.tc("TC-05")`.

Two kinds of people use the system. A **researcher** prepares data and trains and compares models. A **security
analyst** applies a trained model and looks at the results without programming.

**Not included:** live capture, real-time detection, blocking attacks, wireless networks, packet contents.

## Functions

| Id | Function |
|---|---|
| UC-1.1 | Import flow files of a public dataset |
| UC-1.2 | Extract flows from a packet capture |
| UC-1.3 | Clean, split and scale flows |
| UC-1.4 | Build graphs of hosts and flows |
| UC-2.1 | Simulate an attack in an isolated network |
| UC-3.1 | Train a model without a graph |
| UC-3.2 | Train a graph neural network |
| UC-4.1 | Label flows with a class and a confidence |
| UC-4.2 | Look at the results of a detection |
| UC-5.1 | Evaluate a model |
| UC-5.2 | Compare models |

## Qualities

| Id | Requirement |
|---|---|
| NFR-1 | Inference time is measured: per batch of graphs for a graph model, on the same flows for the others |
| NFR-2 | Precision, recall, F1, ROC-AUC and the confusion matrix are reported |
| NFR-3 | Results are shown per class and averaged over classes, never as accuracy alone |
| NFR-4 | Models that are compared use the same data |
| NFR-5 | Test data plays no part in training, preprocessing or the choice of settings |
| NFR-6 | Every trained model and result is stored with the data and settings that produced it |
| NFR-7 | Results can be viewed in a dashboard without programming |
| NFR-8 | Python and open source libraries |
| NFR-9 | Runs on a Linux workstation; a GPU is optional |
| NFR-10 | Simulation uses an open source network simulator on Linux |
| NFR-11 | Code and its documentation live in this repository |
| NFR-12 | For each data source, the features and the mapping of its labels to our classes are documented |
| NFR-13 | Only public datasets and simulated traffic; no traffic of real users, no payloads |
| NFR-14 | The terms of each dataset are respected; no dataset is redistributed here |
| NFR-15 | Simulated attacks never leave the simulated network |

## Classes

Every flow gets one class: benign, DoS or DDoS, reconnaissance (such as port scans), botnet, brute force, web
attack, infiltration, or unknown for an attack that fits none of them.

## System test cases

| Id | Shows | What is done | Expected |
|---|---|---|---|
| TC-01 | UC-1.1, NFR-12 | Import the flow files of a dataset | Labels are mapped to our classes, and flows per class are shown |
| TC-02 | UC-1.1 | Import a file in a wrong format | The problem is reported and nothing is stored |
| TC-03 | UC-1.2 | Import a simulated capture with its ground truth | Flows are extracted and labelled |
| TC-04 | UC-1.3, NFR-5 | Clean and split | No flow is in two parts, everything fitted uses training data only, and the imported data is unchanged |
| TC-05 | UC-1.4 | Build window graphs from a short known list of flows | Nodes, edges and windows match a calculation by hand |
| TC-06 | UC-2.1, NFR-10, NFR-15 | Simulate a port scan | Capture and ground truth are stored, and nothing leaves the simulation |
| TC-07 | UC-3.1, NFR-6 | Train a random forest | It is stored with its settings, data and validation results |
| TC-08 | UC-3.2, NFR-6, NFR-9 | Train a graph neural network on Linux without a GPU | It finishes and is stored in the same way |
| TC-09 | UC-4.1 | Apply a model to test traffic | Every flow gets a class and a confidence, and the hosts of each attack are listed |
| TC-10 | UC-4.1 | Apply a model to traffic with other features | It says why this is impossible, and stops |
| TC-11 | UC-4.2, NFR-7 | Open a result in the dashboard and filter by class | Hosts and flows of the attack are marked |
| TC-12 | UC-5.1, NFR-1 to NFR-3 | Evaluate on the test part | All metrics per class and averaged, the confusion matrix, and the inference time |
| TC-13 | UC-5.2, NFR-4 | Compare a graph model with another model on the same test part | Both are shown side by side |
| TC-14 | UC-1.4 to UC-5.2 | Run the whole path twice on synthetic data with the same seed | Everything except measured times is identical |
| TC-15 | UC-2.1, UC-4.1 | Apply a model trained on a public dataset to simulated attacks | Precision and recall are measured |
