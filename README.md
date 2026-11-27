# PulseGraph

<div align="center">

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-Graph_Neural_Networks-3C5280?style=for-the-badge&logo=pytorch&logoColor=white)](https://pyg.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OSMnx](https://img.shields.io/badge/OSMnx-Road_Networks-4CAF50?style=for-the-badge&logo=openstreetmap&logoColor=white)](https://osmnx.readthedocs.io/)
[![NetworkX](https://img.shields.io/badge/NetworkX-Graph_Theory-005571?style=for-the-badge&logo=networkx&logoColor=white)](https://networkx.org/)
[![Pytest](https://img.shields.io/badge/Pytest-Testing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![PWA](https://img.shields.io/badge/PWA-Mobile_Offline-5A0FC8?style=for-the-badge&logo=pwa&logoColor=white)](https://web.dev/progressive-web-apps/)
[![Project status](https://img.shields.io/badge/Status-In_Development-orange?style=for-the-badge)](#)
[![Geographic focus](https://img.shields.io/badge/Focus-Abidjan,_C%C3%B4te_d'Ivoire-FCD116?style=for-the-badge&labelColor=3B8AC4)](https://www.openstreetmap.org/search?query=Abidjan)

</div>

**Geospatial Artificial Intelligence System for Spatio-Temporal Traffic Forecasting and Urban Last-Mile Delivery Route Optimization.**

---

## Table of Contents

1. [Context and Problem Statement](#1-context-and-problem-statement)
2. [Mathematical and Algorithmic Architecture](#2-mathematical-and-algorithmic-architecture)
3. [Repository Structure](#3-repository-structure)
4. [Data Sources](#4-data-sources)
5. [Installation and Quickstart](#5-installation-and-quickstart)
6. [Methodology and Governance](#6-methodology-and-governance)
7. [Deployment (Hugging Face Spaces & PWA)](#7-deployment-hugging-face-spaces--pwa)
8. [Technical Documentation](#8-technical-documentation)
9. [Author](#9-author)

---

## 1. Context and Problem Statement

Conventional urban logistics and last-mile delivery platforms rely predominantly on static shortest-path algorithms (standard Dijkstra or A*) evaluated over physical road distances or instantaneous speeds observed at departure time $t_0$.

In rapidly growing metropolitan areas such as **Abidjan**, urban topology is heavily constrained by the Ébrié Lagoon and funneled through critical chokepoints (Henri Konan Bédié, Félix Houphouët-Boigny, Général de Gaulle, and Alassane Ouattara bridges, alongside major highway interchanges). Localized congestion on any of these arteries propagates rapidly across adjacent road segments via spillover effects, rendering static Estimated Time of Arrival (ETA) calculations obsolete within minutes of courier dispatch.

**PulseGraph** addresses this limitation by combining:
* **Spatio-Temporal Traffic Forecasting** across short- and medium-term horizons ($t+15$, $t+30$, and $t+60$ minutes) using Spatio-Temporal Graph Convolutional Networks (**ST-GCN**).
* **Time-Dependent Dynamic Routing** (*Time-Dependent Shortest Path*), where edge traversal costs evolve continuously based on the predicted arrival timestamp at each intersection.
* **Multi-Drop Delivery Route Optimization** (*Vehicle Routing Problem* — VRP) incorporating topological bottleneck risk indices derived from graph theory.

---

## 2. Mathematical and Algorithmic Architecture

### 2.1 Topological Road Network Modeling
The structural road network is modeled as a weighted directed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{W})$, where:
* $\mathcal{V}$ denotes the set of $N = |\mathcal{V}|$ intersections and highway interchanges.
* $\mathcal{E}$ denotes the set of $M = |\mathcal{E}|$ directed road segments.
* $\mathbf{W} \in \mathbb{R}^{N \times N}$ is the weighted adjacency matrix constructed via a thresholded Gaussian kernel over road-network geodesic distances:

$$W_{ij} = \begin{cases} \exp\left(-\dfrac{\text{dist}(v_i, v_j)^2}{\sigma^2}\right) & \text{if } (v_i, v_j) \in \mathcal{E} \text{ and } \exp\left(-\dfrac{\text{dist}(v_i, v_j)^2}{\sigma^2}\right) \ge \epsilon \\ 0 & \text{otherwise} \end{cases}$$

### 2.2 Spectral Graph Analysis and Centrality
To capture natural traffic flow diffusion across the network and quantify structural vulnerability, the **symmetric normalized Laplacian** is defined as:

$$\mathbf{L}_{\text{sym}} = \mathbf{I}_N - \mathbf{D}^{-1/2} \mathbf{W} \mathbf{D}^{-1/2}$$

where $\mathbf{D} \in \mathbb{R}^{N \times N}$ is the diagonal degree matrix with entries $D_{ii} = \sum_{j} W_{ij}$. Simultaneously, **edge betweenness centrality** is computed for each road segment $e \in \mathcal{E}$ to establish a structural bottleneck risk score:

$$C_B(e) = \sum_{s \neq t \in \mathcal{V}} \frac{\sigma_{st}(e)}{\sigma_{st}}$$

where $\sigma_{st}$ is the total number of shortest paths between nodes $s$ and $t$, and $\sigma_{st}(e)$ is the number of those paths traversing edge $e$.

### 2.3 Spatio-Temporal Graph Convolutional Network (ST-GCN)
Given a historical observation tensor $\mathbf{X}_{t-H+1:t} \in \mathbb{R}^{H \times N \times F}$ over a sliding window of $H$ time steps, the network learns a mapping function $f_\theta$ predicting future speeds $\hat{\mathbf{Y}}_{t+1:t+T} \in \mathbb{R}^{T \times N}$ by interleaving:
1. **Causal Temporal Convolutions (TCN)** equipped with Gated Linear Units (GLU) to extract local temporal dynamics.
2. **Graph Convolutions approximated via Chebyshev polynomials** of order $K$, enabling $K$-hop spatial neighborhood aggregation without explicit eigendecomposition of $\mathbf{L}_{\text{sym}}$.

### 2.4 Dynamic Routing and VRP Optimization
The traversal time of an edge $e = (u, v)$ of length $d_e$ entered at timestamp $\tau$ is dynamically evaluated as:

$$c_e(\tau) = \frac{d_e}{\hat{v}_e(\tau)}$$

A **Time-Dependent A\*** algorithm enforces the First-In, First-Out (FIFO) property inherent to road networks to compute optimal trajectories, while a **VRP** solver sequences multi-stop delivery manifests.

---

## 3. Repository Structure

The repository follows a modular `src/`-layout architecture, decoupling specification documents, core mathematical packages, unit tests, and production deployment artifacts:

```text
PulseGraph/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Continuous Integration pipeline (automated pytest suite)
├── app/
│   ├── api/
│   │   ├── Dockerfile              # Container specification for Hugging Face Spaces
│   │   └── main.py                 # FastAPI REST service (ST-GCN inference & VRP routing)
│   └── pwa/
│       ├── index.html              # Interactive geospatial map interface (Leaflet)
│       ├── manifest.json           # Progressive Web App mobile installation manifest
│       └── sw.js                   # Service Worker (offline tile and graph caching)
├── data/
│   ├── raw/                        # Raw immutable datasets (OSM .graphml, METR-LA series)
│   ├── interim/                    # Cleaned topologies (largest strongly connected component)
│   └── processed/                  # Sparse matrices (A, D, L) and normalized PyTorch tensors
├── docs/
│   ├── 01_Note_Cadrage_Globale_PulseGraph.pdf
│   ├── 02_Cahier_des_Charges_Fonctionnel_PulseGraph.pdf
│   └── 03_Roadmap_et_Plan_Operationnel_PulseGraph.pdf
├── models/                         # Serialized model weights (.pt) and feature scalers (.pkl)
├── notebooks/
│   ├── 01_exploration_abidjan.ipynb
│   └── 02_analyse_spectrale.ipynb
├── scripts/
│   ├── build_dataset.py            # End-to-end data preprocessing orchestration
│   └── train_model.py              # ST-GCN training CLI entrypoint
├── src/
│   └── pulsegraph/
│       ├── config.py               # Centralized paths and model hyperparameters
│       ├── data/
│       │   ├── fetch_osm.py        # OpenStreetMap topological extraction (OSMnx)
│       │   └── load_traffic.py     # METR-LA time-series loading and windowing
│       ├── features/
│       │   └── graph_math.py       # Adjacency, Laplacian, and centrality computations
│       ├── models/
│       │   ├── stgcn.py            # PyTorch Geometric ST-GCN architecture
│       │   └── train.py            # Training loop and chronological validation
│       ├── routing/
│       │   ├── dynamic_astar.py    # Time-dependent shortest-path solver
│       │   └── vrp_optimizer.py    # Multi-drop vehicle routing optimizer
│       └── evaluation/
│           └── resilience.py       # Static GPS benchmarking and edge-cut simulation
├── tests/
│   ├── test_graph_math.py          # Spectral property and matrix symmetry unit tests
│   └── test_routing.py             # Dynamic routing consistency unit tests
├── .gitignore
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 4. Data Sources

1. **Abidjan Urban Road Topology (OpenStreetMap)**:
   * Automated extraction via `OSMnx` targeting primary arterial infrastructure (`motorway`, `trunk`, `primary`, `secondary`).
   * Extraction of the largest strongly connected component to guarantee numerical stability of the graph Laplacian operator.
2. **Traffic Time-Series Benchmark (METR-LA)**:
   * Standard spatio-temporal traffic benchmark comprising 207 loop detectors recording average speeds at 5-minute intervals over 4 months (34,272 time steps).
   * Used to train and rigorously benchmark the `ST-GCN` architecture on real-world congestion propagation dynamics prior to transfer onto the Abidjan road graph.

---

## 5. Installation and Quickstart

### Prerequisites
* Python 3.10 or higher
* Git

### Environment Setup
```bash
git clone https://github.com
cd PulseGraph

python3 -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Running Mathematical Unit Tests
```bash
pytest tests/
```

---

## 6. Methodology and Governance

Project execution follows the **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*) lifecycle, tracked via a five-stage Kanban workflow (*Backlog*, *To Do*, *In Progress*, *Mathematical Validation*, *Done*).


* **Phase 1 (Business & Data Understanding)**: Functional specifications, OSM topological extraction, and exploratory spatial analysis.
* **Phase 2 (Data Preparation & Linear Algebra)**: Spectral matrix construction ($\mathbf{A}, \mathbf{D}, \mathbf{L}$), betweenness centrality computation, and leak-free chronological sliding windows.
* **Phase 3 (Spatio-Temporal Modeling)**: Training and regularization of the `ST-GCN` architecture in PyTorch Geometric.
* **Phase 4 (Routing & Resilience Evaluation)**: Implementation of `Dynamic A*`, `VRP` multi-stop sequencing, and bridge/artery outage simulations.
* **Phase 5 (Production Deployment)**: Containerized FastAPI deployment on Hugging Face Spaces and mobile PWA rollout.

---

## 7. Deployment (Hugging Face Spaces & PWA)

The production system enforces a clean separation between scientific computation and client presentation:
* **Inference Backend (`app/api/`)**: RESTful microservice built with **FastAPI**, containerized via **Docker**, and hosted on **Hugging Face Spaces**, exposing `/predict-traffic`, `/optimize-route`, and `/simulate-incident`.
* **Mobile Frontend (`app/pwa/`)**: Lightweight **Progressive Web App** powered by **Leaflet.js** for vector map rendering, paired with a `manifest.json` and `Service Worker` enabling native mobile installation and offline caching of the base road network.

---

## 8. Technical Documentation

Complete project specifications (in French) are maintained in PDF format within the `docs/` directory:
* [`01_Note_Cadrage_Globale_PulseGraph.pdf`](docs/01_Note_Cadrage_Globale_PulseGraph.pdf): Strategic vision, urban mobility context, and mathematical foundations.
* [`02_Cahier_des_Charges_Fonctionnel_PulseGraph.pdf`](docs/02_Cahier_des_Charges_Fonctionnel_PulseGraph.pdf): Detailed functional requirements, user workflows, and MVP acceptance criteria.
* [`03_Roadmap_et_Plan_Operationnel_PulseGraph.pdf`](docs/03_Roadmap_et_Plan_Operationnel_PulseGraph.pdf): Six-week operational roadmap and technical risk mitigation plan.
