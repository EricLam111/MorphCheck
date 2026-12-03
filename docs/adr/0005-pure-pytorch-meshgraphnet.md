# Implement MeshGraphNet in Pure PyTorch Instead of PyTorch Geometric

PyTorch Geometric relies on compiled native extensions (`torch_scatter`, `torch_sparse`) that frequently break across newer Python versions (such as Python 3.14) and mismatched Windows/Ubuntu CUDA toolkits. Because our **Base Mesh** GNN needs only standard encoder–processor–decoder message passing over edge indices, we implement MeshGraphNet directly in pure PyTorch using `index_add_`, guaranteeing identical zero-friction execution on CPU (development) and RTX 3060 CUDA (training).

## Considered Options

- **PyTorch Geometric (PyG)**: Rich library of prebuilt graph layers, but introduces brittle native wheel dependencies across Windows dev and Ubuntu GPU environments under hackathon time pressure.
