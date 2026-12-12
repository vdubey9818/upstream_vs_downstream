# Upstream reciprocity versus downstream reciprocity: Catalyzing cooperation

**Vikash Kumar Dubey and Sagar Chakraborty**

This repository accompanies our study of how downstream reciprocity affects the persistence of upstream reciprocity in populations with defectors. We compare a **baseline system** containing upstream reciprocators and defectors with a **full system** that also includes downstream reciprocators.

The simulation codes, numerical data, and plotting scripts are
organized into separate folders corresponding to the figures
in the manuscript. The figures can be reproduced using the
provided numerical data and the corresponding plotting scripts
without rerunning the simulations.

## Figure guide

| Figure | Question or analysis | Where to start |
| --- | --- | --- |
| [1](Fig.%201/) | Feasibility, stability and bistability in the theoretical model | [Mathematica notebook](Fig.%201/perturbative_solution_theoretical_model.nb) and subplots (a)–(c) |
| [4](Fig.%204/) | Non-overlapping generations (NG) on regular networks | [Baseline](Fig.%204/subplot%20%28a%29/) · [Full](Fig.%204/subplot%20%28b%29/) |
| [5](Fig.%205/) | Overlapping generations with global resetting (OGG) | [Baseline](Fig.%205/subplot%20%28a%29/) · [Full](Fig.%205/subplot%20%28b%29/) |
| [6](Fig.%206/) | Overlapping generations with local resetting (OGL) | [Baseline](Fig.%206/subplot%20%28a%29/) · [Full](Fig.%206/subplot%20%28b%29/) |
| [7](Fig.%207/) | Clustering and contacts between behavioural types | Select [subplot (a)](Fig.%207/subplot%20%28a%29/) through [subplot (f)](Fig.%207/subplot%20%28f%29/) |
| [8](Fig.%208/) | Asynchronous versus semi-synchronous updating at N = 50 | [OGG](Fig.%208/OGG/) · [OGL](Fig.%208/OGL/) |
| [9](Fig.%209/) | Erdős–Rényi networks | [Baseline](Fig.%209/UD/) · [Full](Fig.%209/UDnD/) |
| [10](Fig.%2010/) | Watts–Strogatz networks | [Baseline](Fig.%2010/UD/) · [Full](Fig.%2010/UDnD/) |
| [11](Fig.%2011/) | Barabási–Albert networks | [Baseline](Fig.%2011/UD/) · [Full](Fig.%2011/UDnD/) |

## Reproducing the Figures

The numerical data and corresponding Python plotting scripts are
provided in the respective figure folders. To reproduce a plot,
navigate to the appropriate subfolder and execute the plotting
script using Python 3.

For example, to reproduce the results for the full system with
overlapping generations and global resetting (OGG) on an
Erdős–Rényi network (Fig. 9), navigate to the folder
[Fig. 9/UDnD/OGG](Fig.%209/UDnD/OGG/) and execute:

```bash
python plotting.py
```

The plotting script reads the numerical data stored in
`ER_average_N=100_p=0.1_R=100.txt`. The five columns of this
file correspond to:

1. Generation number
2. Frequency of upstream reciprocators
3. Frequency of downstream reciprocators
4. Frequency of defectors
5. Cooperation level

The script generates two plots showing the temporal evolution
of these quantities and their final values, respectively.
The same procedure can be followed for the other network
topologies and evolutionary update mechanisms using their
corresponding plotting scripts.
For simulations and the other analyses, install the additional Python packages as needed.

```powershell
python -m pip install networkx numba scipy tqdm
```

Run each script **from its own directory** so relative file paths resolve correctly. Some simulations run for 10 million generations and use multiple CPU cores. Check the settings before launching a full run. A new stochastic run can give different numerical values.

## How to navigate the subfolders

### Figure 1 — Theoretical model

Run `perturbative_solution_theoretical_model.nb` in Wolfram Mathematica to generate the two Jacobian files. They are omitted from the repository because of their size. Place each file beside the corresponding Python script.

| Subplot | Input | Script |
| --- | --- | --- |
| [(a)](Fig.%201/subplot%20%28a%29/) | `jacobian_data.txt` | `fixed_point_feasibility_and_stability.py` |
| [(b)](Fig.%201/subplot%20%28b%29/) | `jacobian_data_downstream.txt` | `fixed_point_feasibility_and_stability.py` |
| [(c)](Fig.%201/subplot%20%28c%29/) | `region_fp1.npy` and `region_fp2.npy` | `bistability.py` |

The two NumPy arrays are already included in subplot (c). If you regenerate them in (a) and (b), copy the new arrays into (c) before running `bistability.py`. Each subplot also contains `phase_diagram.py`.

### Figures 4–6 — Regular networks

Choose **subplot (a)** for the baseline or **subplot (b)** for the full system. Then follow the Roman numerals printed on the panel.

| Analysis | Baseline | Full system |
| --- | --- | --- |
| Population size and degree sweep | (i)–(iii) | (i)–(iv) |
| Population-size dependence | (iv) | (v) |
| Degree dependence at a selected population size | (v) | (vi) |

Folders named `N=50`, for example, contain runs for 50 individuals. For a single run, open the population-size folder. For plots combining several sizes, use the plotting script in the parent panel folder. [Figure 5(b)(v)](Fig.%205/subplot%20%28b%29/subplot%20%28b%29%20%28v%29/) also contains five ensemble folders and `taking_average.py`.

### Figure 7 — Clustering

Each panel has its own `clustering measures.py` and `bar_graph.py`. To redraw a bar graph from the supplied data, run `python bar_graph.py` in the corresponding subplot folder.

### Figure 8 — Update frequency

Choose the resetting rule first, then the behavioural types, then the update schedule.

- `OGG` resets gratitude and public image globally. `OGL` resets them locally.
- `UDf` is the baseline system. `UDDf` is the full system.
- `10%_semi_synchronous` contains 0.1N update attempts per generation. The single-attempt folders are named `asynchronous` in the full system and `aynchronous` in the baseline system.



### Figures 9–11 — Heterogeneous networks

Choose `UD` for the baseline or `UDnD` for the full system, then select `NG`, `OGG` or `OGL`. All three topologies use N = 100.

| Folder | Network generator | Parameters in the scripts |
| --- | --- | --- |
| Figure 9 | `erdos_renyi_graph` | Edge probability p = 0.1 |
| Figure 10 | `watts_strogatz_graph` | Initial degree 10, rewiring probability p = 0.05 |
| Figure 11 | `barabasi_albert_graph` | m = 5 attachments per new node |

Use `plotting.py` to read the saved data. To generate new data, run `indirect_up_def_parallel.py` for the baseline or `indirect_up_down_def_parallel.py` for the full system in a separate working copy.

The data filenames in Figures 10 and 11 retain the `ER_average` prefix. Use the figure directory to identify the topology. In these filenames, `R=100` denotes the number of network realizations. In the manuscript, R denotes the number of interaction rounds per generation.
