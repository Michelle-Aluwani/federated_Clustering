# federated_Clustering

A federated K-Means clustering implementation in C using MPI. The project distributes the MNIST dataset across multiple worker processes, where each worker performs local K-Means training and a central server aggregates the local models using federated averaging.

## Features

- Serial and MPI implementations of K-Means clustering
- Federated learning architecture with one server and multiple workers
- MNIST handwritten digit dataset
- Non-IID data simulation using image rotations
- Federated averaging with MPI collective communication
- Performance comparison between centralized and distributed training

## MPI Communication

The implementation uses MPI collective operations throughout the training process:

- **MPI_Scatterv:** Distributes partitions of the MNIST dataset to worker processes.
- **MPI_Bcast:** Broadcasts the current global centroids from the server to all workers.
- **MPI_Reduce:** Aggregates local centroid updates at the server to compute the new global model.

Training continues until the centroids converge or the maximum number of iterations is reached.

## Project Files

- `serial_main.c` – Serial K-Means implementation
- `par_main.c` – MPI federated K-Means implementation
- `run.sh` – Benchmark automation script
- `Makefile` – Build system

## How to Build

```bash
make
```

This creates:

```
serial_main
par_main
```

## How to Run

```bash
bash run.sh
```

This will:

- Run the serial implementation
- Execute the MPI implementation using multiple worker counts
- Measure execution time
- Compute clustering accuracy
- Record convergence iterations
- Calculate speedup relative to the serial implementation
- Produce a summary of the results

## Output

The benchmark reports:

- Serial runtime
- Parallel runtime
- Clustering accuracy
- Number of iterations to convergence
- Speedup over the serial implementation

Results are also written to:

```
results.txt
```

## Manual Execution

Serial:

```bash
./serial_main
```

Parallel (example with 4 MPI processes):

```bash
mpirun -np 4 ./par_main
```

## Clean Build

```bash
make clean
```
