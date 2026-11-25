# Large Drug Discovery Model (LDDM)
[![bioRxiv preprint](https://img.shields.io/badge/bioRxiv-preprint-B31B1B)](https://doi.org/10.64898/2026.09.15.751537)
[![Zenodo models and data](https://img.shields.io/badge/Zenodo-models%20%26%20data-007EC6)](https://doi.org/10.5281/zenodo.22754501)

![](docs/lddm.png)

Official code repository for "A Unified 3D Generative Model for Synthesizable Structure-Based Drug Design".
LDDM is a pocket-conditioned generative model that supports a broad range of molecular modeling tasks within a single model:
- De novo design
- Fragment growing
- Fragment linking
- Docking
- Partial docking (e.g. for covalent ligands)
- Locally programmable design
- Synthesizable design in virtual chemical spaces

We have tested many of these capabilities in prospective ligand design case studies. Read more about our experimental results on [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.09.15.751537v1).

## Setup

### Environment

Clone the repository:
```bash
git clone https://github.com/LPDI-EPFL/lddm.git
cd lddm
```
Then, install the CUDA environment for all workflows:
```bash
uv sync --extra cuda --frozen
```
This installs packages in `.venv` in the work directory. The `cpu` and `cuda` extras are mutually exclusive, and installation takes about 3 to 4 minutes.

To use the environment, run scripts with:
```bash
uv run --extra cuda path/to/script.py
```
or activate the environment before running python:
```bash
source .venv/bin/activate
python path/to/script.py
```

### Tested platform, and hardware

LDDM 0.1.0 was tested on Red Hat Enterprise Linux 9.4 (x86-64) with `uv` 0.11.32, Python 3.11.15, NumPy 1.26.4, and RDKit 2023.9.6. The CUDA environment used PyTorch 2.6.0+cu124 and `torch-scatter` 2.1.2+pt26cu124; the CPU environment used PyTorch 2.6.0+cpu and `torch-scatter` 2.1.2+pt26cpu. The pinned dependencies for both environments are recorded in `uv.lock`.

Sampling with the CPU environment takes 5-10x longer than with an accelerator.

All runtime estimates in this README include program startup. GPU estimates refer to one NVIDIA H100 2g.24GB MIG partition with four CPU cores and 20 GB of system memory. CPU estimates refer to eight Intel Xeon Platinum 8360Y cores and 32 GB of system memory.

### CPU-only basic sampling

The four basic examples below (de novo design, fragment-based design, docking, and partial docking) can also run without a GPU. From the repository root, install the CPU environment:

```bash
uv sync --extra cpu --frozen
source .venv/bin/activate
```

Run any of the four basic example commands with `--device cpu` added. If using `uv run` instead of activating `.venv`, use `uv run --extra cpu python scripts/sample.py ... --device cpu`.

### Docker container

In case you don't have [`uv`](https://docs.astral.sh/uv/) installed, we also provide a lightweight [Docker](https://www.docker.com/) container, which can be used as a starting working environment.
In addition to `uv`, [Gnina](https://github.com/gnina/gnina) and [Reduce](https://github.com/rlabduke/reduce) are already pre-installed, which are required for the programmable design workflows. The Python packages must be installed separately via `uv sync --extra cuda --frozen`, as described above.

You can pull the image from Docker Hub:
```bash
docker pull schneuing/lddm:0.1.0
```

For CUDA workflows, give the container access to your system's GPU and the `.venv` folder.

### Checkpoint, geometry reference

Download a pretrained checkpoint from [Zenodo](https://zenodo.org/records/22754501):
```bash
wget -P checkpoints/ https://zenodo.org/records/22754501/files/lddm.ckpt
```

We provide two checkpoints with different licenses. The main checkpoint (`CD+BB+BN`) was partially trained on [BindingNet](http://bindingnetv2.huanglab.org.cn/documentation) which was published with a more restrictive [CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license. The checkpoint without BindingNet is released under MIT License.

| Model | Link | Description | License |
|---|---|---|---|
| `CD+BB+BN` | https://zenodo.org/records/22754501/files/lddm.ckpt | Model used for experiments in the paper | [CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `CD+BB` | https://zenodo.org/records/22754501/files/lddm_CDBB.ckpt | Model trained without BindingNet | MIT |

For programmable design, synthesizable design, or 3D validity evaluation, download the geometry reference from Zenodo:
```bash
wget -P data/validity3d/ https://zenodo.org/records/22754501/files/ligands.sdf
```

## Basic usage examples

### De novo design

```bash
python scripts/sample.py design \
    --protein examples/kras.pdb \
    --ref_ligand examples/kras_ref_ligand.sdf \
    --checkpoint checkpoints/lddm.ckpt \
    --output examples/de_novo_samples.sdf
```

Estimated runtime: **about 1 minute 20 seconds on the H100** or **about 12 minutes on the eight-core CPU setup**, producing an SDF with 10 molecule records at `examples/de_novo_samples.sdf`.

### Fragment-based design

```bash
python scripts/sample.py design \
    --protein examples/kras.pdb \
    --ref_ligand examples/kras_ref_ligand.sdf \
    --ligand examples/kras_frag.sdf \
    --checkpoint checkpoints/lddm.ckpt \
    --output examples/grown_samples.sdf
```

Estimated runtime: **about 50 seconds on the H100** or **about 14 minutes on the eight-core CPU setup**, producing an SDF with 10 molecule records at `examples/grown_samples.sdf`.

### Docking

```bash
python scripts/sample.py dock \
    --protein examples/kras.pdb \
    --ref_ligand examples/kras_ref_ligand.sdf \
    --ligand examples/kras_ref_ligand.sdf \
    --checkpoint checkpoints/lddm.ckpt \
    --output examples/docked_samples.sdf
```

Estimated runtime: **about 55 seconds on the H100** or **about 6 minutes on the eight-core CPU setup**, producing an SDF with 10 molecule records at `examples/docked_samples.sdf`.

### Partial docking

```bash
python scripts/sample.py dock \
    --protein examples/kras.pdb \
    --ref_ligand examples/kras_ref_ligand.sdf \
    --ligand examples/kras_ref_ligand.sdf \
    --atoms_to_dock 16 17 18 19 20 21 24 25 26 27 28 29 30 31 \
    --checkpoint checkpoints/lddm.ckpt \
    --output examples/partially_docked_samples.sdf
```

Estimated runtime: **about 45 seconds on the H100** or **about 5 minutes 30 seconds on the eight-core CPU setup**, producing an SDF with 10 molecule records at `examples/partially_docked_samples.sdf`.

### Important parameters

| Parameter | Mode | Default | Description |
|---|---|---|---|
| `--n_samples` | both | `10` | Number of molecules to generate. |
| `--molecule_size` | design | histogram | Target ligand size: an integer, `uniform_<low>_<high>`, or omit to sample from the pocket-conditioned size histogram. In `dock` the size is fixed to the input molecule. |
| `--atoms_to_dock` | dock | whole molecule | Atom indices whose positions are generated (partial docking); all other atoms keep their input coordinates. |
| `--n_steps` | both | `100` | Number of integration steps of the sampling process (higher = slower, usually better). |
| `--sampler` | both | `ForwardEuler` | ODE sampler: `ForwardEuler` or `HeunSampler`. |
| `--sampling_noise` | both | `5.0` | Scale of the stochastic noise injected into atom coordinates during sampling. |
| `--batch_size` | both | `--n_samples` | Number of samples generated per forward pass (lower it if you hit OOM). |
| `--n_frames` | both | `None` | If set, save a sampling trajectory with this many frames (one sample only) instead of a batch of final molecules. |
| `--return_projected_final` | both | off | With `--n_frames`, project each frame onto the clean final prediction instead of the raw noisy state. |
| `--seed` | both | `None` | Random seed for reproducible sampling. |
| `--device` | both | `cuda:0` | Device to run on, e.g. `cuda:0` or `cpu`. |

## Advanced sampling

![](docs/synthgen.png)

> [!NOTE]
> On first use, the geometry evaluator compiles reference distributions and caches
> them beside `data/validity3d/ligands.sdf`. This can take substantial time before sampling starts.

### Programmable design

```bash
python scripts/generate_programmable_design.py configs/controlled_generation/programmable_design.yml
```

Estimated runtime: **about 7 minutes** for the default KRAS example. Our reference run produced an SDF with 144 molecules at `output/kras_programmable_samples.sdf`, plus a pocket PDB and per-molecule CSV in `output/`.

### Synthesizable design

[Enamine REAL](https://enamine.net/compound-collections/real-compounds/real-space-navigator) reactions and building blocks require a license and cannot be
redistributed here. For this demonstration, we provide a smaller chemical space
of 44,944 building blocks and three reactions derived from
[SynSpace](https://github.com/whitead/synspace), with precomputed reaction-to-building-block
mappings. 
If you want to use synthesizable design with Enamine REAL, please [request a license](https://enamine.atlassian.net/servicedesk/customer/portal/23/group/312/create/3814) directly from Enamine and refer to the [REAL Input Data (RID) reference guide](https://jirasync.blob.core.windows.net/public/REAL_Input_Data_RID_Reference_Guide.pdf) for more information.

Download the SynSpace data from Zenodo:
```bash
wget -P data/synspace/ https://zenodo.org/records/22754501/files/building_blocks.csv
wget -P data/synspace/ https://zenodo.org/records/22754501/files/building_blocks.pkl
wget -P data/synspace/ https://zenodo.org/records/22754501/files/reactions.json
wget -P data/synspace/ https://zenodo.org/records/22754501/files/reaction_to_building_blocks.csv
wget -P data/synspace/ https://zenodo.org/records/22754501/files/reaction_to_building_blocks.pkl
```

For your own chemical space, provide a building-block CSV with unique `id` and
`smiles` columns and a reaction JSON list. Each reaction must have two reactants
and one product, for example:

```json
[
    {
        "id": "amide", 
        "reaction": "[C:1](=[O:2])[O;H1].[N;H1,H2:3]>>[C:1](=[O:2])[N:3]", 
        "explicit_hs": false
    }
]
```

```bash
python scripts/prepare_chemical_space.py \
    --building-blocks path/to/building_blocks.csv \
    --reactions path/to/reactions.json \
    --output data/chemical_spaces/custom
```

The script validates the molecules, computes fingerprints, and assigns blocks to
reaction roles by SMARTS matching. To preserve curated assignments, add
`--memberships path/to/memberships.csv` with columns `reaction_id`, `reactant_role`
(`0` or `1`, in SMARTS order), and `building_block_id`. Set the resulting paths in
`configs/controlled_generation/synthesizable_design.yml`:

```yaml
itergen_params:
  reaction_path: data/chemical_spaces/custom/reactions.json
  building_blocks_path: data/chemical_spaces/custom/building_blocks.pkl
  reaction_to_compound_path: data/chemical_spaces/custom/reaction_to_building_blocks.pkl
```

Run synthesizable design with the following command:

```bash
python scripts/generate_programmable_design.py configs/controlled_generation/synthesizable_design.yml
```

Estimated runtime: **about 22 minutes** for the default KRAS example. Our reference run produced an SDF with 27 molecules at `output/kras_synthesizable_samples.sdf`, plus a pocket PDB and per-molecule CSV in `output/`.

## Citing this work

When using LDDM in your research, please cite our paper:

```bibtex
@article{igashov2026lddm,
  title={A Unified 3D Generative Model for Synthesizable Structure-Based Drug Design},
  author={Igashov, Ilia and Schneuing, Arne and Dobbelstein, Adrian W. and Morozova, Irina and Neeser, Rebecca M. and Zielinski, Kara and Abriata, Luciano Andres and Petruzzella, Aaron S. and Pavel Iosub, David R. and Gampp, Olivia and Lyubimov, Artem Y. and Elizarova, Evgenia and Ferrara, Isabella and Sousa, Pedro M. F. and Lemos, Ana R. and Testori, Fabio and Miranda Herrera, Pierre A. and Kanis, Laurin and Schmidt, Joseph and Braza, Mac Kevin E. and Amaro, Rommie E. and Thom{\"a}, Nicolas and Ferraris, Davide M. and Riek, Roland and Fraser, James S. and Schwaller, Philippe and Bronstein, Michael and Correia, Bruno},
  year = {2026},
  doi = {10.64898/2026.09.15.751537},
  publisher = {Cold Spring Harbor Laboratory},
  URL = {https://www.biorxiv.org/content/early/2026/09/18/2026.09.15.751537},
  journal = {bioRxiv}
}
```

## Reproduction instructions

Samples/metrics for reproducing computational benchmarks and experimental raw data can be downloaded from [zenodo.org/records/23097713/files/data-20261002T080534Z-1-001.zip](https://zenodo.org/records/23097713/files/data-20261002T080534Z-1-001.zip).
