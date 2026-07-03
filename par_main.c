#include <stdio.h>
#include <mpi.h>
#include <math.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>

#define INPUTNODES 784
#define OUTPUT_NODES 10
#define CLUSTERS 10
#define TRAININGIMAGES 60000
#define NUM_TEST_IMAGES 10000
#define IMG_DIM 28

double (*trainingimages)[INPUTNODES] = NULL;
double (*test_images)[INPUTNODES] = NULL;
int *training_labels = NULL;
int *test_labels = NULL;
double clusters = CLUSTERS;

// Global variables for accuracy tracking
int correct_predictions = 0;
int total_predictions = 0;

void load_mnist()
{
    //printf("WE ARE IN THE LOAD_MNIST FUNCTION\n");

    FILE *trainingimg_file = fopen("mnist_train_images.bin", "rb");
    if (trainingimg_file == NULL)
    {

        printf("Error opening traning images\n");
        return;
    }

    for (int i = 0; i < TRAININGIMAGES; i++)
    {
        for (int j = 0; j < INPUTNODES; j++)
        {

            unsigned char pixel;
            if (fread(&pixel, sizeof(unsigned char), 1, trainingimg_file) != 1)
            {
                printf("Error reading training image %d, pixel %d\n", i, j);
                exit(1);
            }
            trainingimages[i][j] = (double)pixel / 255.0;
        }
    }
    // Open the test images file
    FILE *test_images_file = fopen("mnist_test_images.bin", "rb");
    if (test_images_file == NULL)
    {
        printf("Error opening test images file\n");
        exit(1);
    }

    // Open the test labels file
    FILE *test_labels_file = fopen("mnist_test_labels.bin", "rb");
    if (test_labels_file == NULL)
    {
        printf("Error opening test labels file\n");
        exit(1);
    }
    // Open the training labels file
    FILE *training_labels_file = fopen("mnist_train_labels.bin", "rb");
    if (training_labels_file == NULL)
    {
        printf("Error opening training labels file\n");
        exit(1);
    }

    // Read the test images
    for (int i = 0; i < NUM_TEST_IMAGES; i++)
    {
        for (int j = 0; j < INPUTNODES; j++)
        {
            unsigned char pixel;
            if (fread(&pixel, sizeof(unsigned char), 1, test_images_file) != 1)
            {
                printf("Error reading test image %d, pixel %d\n", i, j);
                exit(1);
            }
            test_images[i][j] = (double)pixel / 255.0;
        }
    }

    // Read the test labels
    for (int i = 0; i < NUM_TEST_IMAGES; i++)
    {
        unsigned char label;
        if (fread(&label, sizeof(unsigned char), 1, test_labels_file) != 1)
        {
            printf("Error reading test label %d\n", i);
            exit(1);
        }

        test_labels[i] = (int)label;
    }

    for (int i = 0; i < TRAININGIMAGES; i++)
    {
        unsigned char label;
        if (fread(&label, sizeof(unsigned char), 1, training_labels_file) != 1)
        {
            printf("Error reading training label %d\n", i);
            exit(1);
        }
        training_labels[i] = (int)label;
    }

    //printf("WE EXITED LOAD_MNIST FUNCTION\n");
    fclose(trainingimg_file);
    fclose(test_images_file);
    fclose(test_labels_file);
    fclose(training_labels_file);
}

int Mycluster(double *imagedata, double (*clusterdata)[INPUTNODES])
{
    double sum = 100000000.0;
    int clusteridx = -1;
    for (int j = 0; j < CLUSTERS; j++)
    {
        double dist = 0.0;
        for (int i = 0; i < INPUTNODES; i++)
        {
            dist += ((imagedata[i] - clusterdata[j][i]) * (imagedata[i] - clusterdata[j][i]));
        }
        dist = sqrt(dist);
        if (dist < sum)
        {
            sum = dist;
            clusteridx = j;
        }
    }
    return clusteridx;
}

void newclusterpts(double newpts[][INPUTNODES], int *clusteridx, double mydata[][INPUTNODES], int index, int mysize)
{
    if (mysize == 0)
        return;
    for (int i = 0; i < INPUTNODES; i++)
    {
        double num = 0.0;
        for (int j = 0; j < mysize; j++)
        {
            int idx = clusteridx[j];
            num += mydata[idx][i];
        }
        num = num / mysize;
        newpts[index][i] = num;
    }
}

void serialkmeans(double mydata[][INPUTNODES], double mycentroids[][INPUTNODES], double mynewcentroids[][INPUTNODES], int size)
{
    // int num = (TRAININGIMAGES / size) * INPUTNODES;
    int nums = TRAININGIMAGES / size;
    int centroidlists[10][nums];
    int clustersizes[10] = {0};

    for (int k = 0; k < nums; k++)
    {
        int clus = Mycluster(mydata[k], mycentroids);
        centroidlists[clus][clustersizes[clus]] = k;
        clustersizes[clus]++;
    }

    for (int g = 0; g < CLUSTERS; g++)
    {
        newclusterpts(mynewcentroids, centroidlists[g], mydata, g, clustersizes[g]);
    }
}

void rotate90(double *src, double *dst)
{
    for (int r = 0; r < IMG_DIM; r++)
        for (int c = 0; c < IMG_DIM; c++)
            dst[c * IMG_DIM + (IMG_DIM - 1 - r)] = src[r * IMG_DIM + c];
}

void apply_rotation(double data[][INPUTNODES], int n, int times)
{
    double tmp[INPUTNODES];
    times = times % 4;
    for (int i = 0; i < n; i++)
        for (int t = 0; t < times; t++)
        {
            rotate90(data[i], tmp);
            memcpy(data[i], tmp, INPUTNODES * sizeof(double));
        }
}

void map_clusters_to_labels(double centroids[CLUSTERS][INPUTNODES], double training_data[TRAININGIMAGES][INPUTNODES], int *training_labels_array, int clusters_count, int *cluster_to_digit_map)
{
    // 2D array to count occurrences: clusters x digits (0-9)
    int counts[CLUSTERS][OUTPUT_NODES] = {0};

    // For each training image
    for (int i = 0; i < TRAININGIMAGES; i++)
    {
        // Find which cluster this image belongs to
        int cluster_idx = Mycluster(training_data[i], centroids);

        // Get the true label of this image
        int true_label = training_labels_array[i];

        // Increment the count for this cluster and digit
        if (cluster_idx >= 0 && cluster_idx < CLUSTERS &&
            true_label >= 0 && true_label < OUTPUT_NODES)
        {
            counts[cluster_idx][true_label]++;
        }
    }

    // Keep track of which digits have already been assigned
    int digit_assigned[OUTPUT_NODES] = {0};

    // Initialize all cluster mappings to -1 (unassigned)
    for (int i = 0; i < CLUSTERS; i++)
    {
        cluster_to_digit_map[i] = -1;
    }

    // We need to assign all 10 clusters to 10 digits (0-9)
    // Each digit can only be used once
    for (int assignment = 0; assignment < CLUSTERS; assignment++)
    {
        int best_cluster = -1;
        int best_digit = -1;
        int best_count = -1;

        // Find the highest remaining count among unassigned clusters and unassigned digits
        for (int i = 0; i < CLUSTERS; i++)
        {
            // Skip if this cluster is already assigned
            if (cluster_to_digit_map[i] != -1)
                continue;

            for (int j = 0; j < OUTPUT_NODES; j++)
            {
                // Skip if this digit is already assigned
                if (digit_assigned[j])
                    continue;

                if (counts[i][j] > best_count)
                {
                    best_count = counts[i][j];
                    best_cluster = i;
                    best_digit = j;
                }
            }
        }

        // Assign the best cluster to the best digit
        if (best_cluster != -1 && best_digit != -1)
        {
            cluster_to_digit_map[best_cluster] = best_digit;
            digit_assigned[best_digit] = 1;
           // printf("Cluster %d is assigned to digit %d (with %d votes)\n", best_cluster, best_digit, best_count);
        }
    }

    // Handle any unassigned clusters (shouldn't happen with 10x10)
    for (int i = 0; i < CLUSTERS; i++)
    {
        if (cluster_to_digit_map[i] == -1)
        {
            // Find any unassigned digit
            for (int j = 0; j < OUTPUT_NODES; j++)
            {
                if (!digit_assigned[j])
                {
                    cluster_to_digit_map[i] = j;
                    digit_assigned[j] = 1;
                    printf("Cluster %d is forced to digit %d (with 0 votes)\n", i, j);
                    break;
                }
            }
        }
    }
}

// Simple test function for K-means clustering
void test_kmeans(double test_data[NUM_TEST_IMAGES][INPUTNODES], int *test_labels_array, double centroids[CLUSTERS][INPUTNODES], int *cluster_to_digit_map)
{
    correct_predictions = 0;
    total_predictions = NUM_TEST_IMAGES;

   // printf("\n=== TESTING K-MEANS CLUSTERING ===\n");

    for (int i = 0; i < NUM_TEST_IMAGES; i++)
    {
        // Find which cluster this test image belongs to
        int cluster_idx = Mycluster(test_data[i], centroids);

        // Get the digit that this cluster represents
        int predicted_digit = cluster_to_digit_map[cluster_idx];

        // Get the true label
        int true_label = test_labels_array[i];

        // Check if prediction is correct
        if (predicted_digit == true_label)
        {
            correct_predictions++;
        }
    }

    double accuracy = (double)correct_predictions / total_predictions * 100.0;
    printf("Testing Accuracy: %.2f%% (%d/%d)\n", accuracy, correct_predictions, total_predictions);
}

int main(int argc, char **argv)
{

    int size, rank, clusters = CLUSTERS;
    // double mycentroids[clusters][INPUTNODES];

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    // printf("STARTING WITH TRAINING DATA DISTRIBUTION\n");

    if (rank == 0)
    {
        trainingimages = malloc(TRAININGIMAGES * sizeof(*trainingimages));
        test_images = malloc(NUM_TEST_IMAGES * sizeof(*test_images));
        training_labels = malloc(TRAININGIMAGES * sizeof(int));
        test_labels = malloc(NUM_TEST_IMAGES * sizeof(int));
        load_mnist();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    int num_workers = size - 1;
    int base = TRAININGIMAGES / num_workers;
    int remainder = TRAININGIMAGES % num_workers;

    int mycount;
    if (rank == 0)
    {
        mycount = 0;
    }
    else
    {
        mycount = base;
        if (rank <= remainder)
        {
            mycount += 1;
        }
    }
    int mynum = mycount * INPUTNODES;

    double (*mydata)[INPUTNODES] = NULL;
    // printf("we are allocationg mydata for rank %d with count %d\n", rank, mycount);
    if (rank != 0)
    {
        mydata = malloc(mycount * sizeof(*mydata));
    }

    if (rank == 0)
    {
        int *sendcounts = malloc(size * sizeof(int));
        int *displs = malloc(size * sizeof(int));
        int offset = 0;

        for (int r = 0; r < size; r++)
        {
            int count_for_rank;
            if (r == 0)
            {
                count_for_rank = 0;
            }
            else if (r <= remainder)
            {
                count_for_rank = base + 1;
            }
            else
            {
                count_for_rank = base;
            }
            sendcounts[r] = count_for_rank * INPUTNODES;
            displs[r] = offset;
            offset += sendcounts[r];
        }

        MPI_Scatterv(&trainingimages[0][0], sendcounts, displs, MPI_DOUBLE, NULL, 0, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        free(sendcounts);
        free(displs);
    }
    else
    {
        MPI_Scatterv(NULL, NULL, NULL, MPI_DOUBLE, &mydata[0][0], mynum, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
    // printf(" we are done scattering for rank %d with count %d\n", rank, mycount);
    // apply rotation to mydata
    if (rank != 0)
    {
        int rotations = (rank - 1) % 4;
        apply_rotation(mydata, mycount, rotations);
    }

    // printf("STARTING WITH CENTROID DISTRIBUTION\n");

    double mynewcentroids[CLUSTERS][INPUTNODES];
    double globalcentroids[clusters][INPUTNODES];
    double oldglobalcentroids[clusters][INPUTNODES];

    // Initialize arrays to zero
    for (int i4 = 0; i4 < clusters; i4++)
    {
        for (int j4 = 0; j4 < INPUTNODES; j4++)
        {
            mynewcentroids[i4][j4] = 0.0;
            globalcentroids[i4][j4] = 0.0;
            oldglobalcentroids[i4][j4] = 0.0;
        }
    }

    // ONLY RANK 0 initializes centroids (from its training data)
    if (rank == 0)
    {
        // printf("Rank 0: Initializing centroids from first %d training images\n", clusters);
        // Initialize centroids with first CLUSTERS training images
        for (int i = 0; i < clusters; i++)
        {
            for (int j = 0; j < INPUTNODES; j++)
            {
                globalcentroids[i][j] = trainingimages[i][j];
            }
        }
     for (int i = 0; i < clusters; i++)
        {
            for (int j = 0; j < INPUTNODES; j++)
            {
                oldglobalcentroids[i][j] = 0.0;
            }
        }
    }

    // Broadcast initial centroids from rank 0 to all workers
    MPI_Bcast(&globalcentroids[0][0], clusters * INPUTNODES, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Workers receive the broadcasted centroids and initialize their local copies
    if (rank != 0)
    {
        for (int i = 0; i < clusters; i++)
        {
            for (int j = 0; j < INPUTNODES; j++)
            {
                // mycentroids[i][j] = globalcentroids[i][j];
                mynewcentroids[i][j] = globalcentroids[i][j];
            }
        }
    }

    int stop = 0;
   int count=0;
    // Synchronize and start parallel timer
    MPI_Barrier(MPI_COMM_WORLD);
    double parallel_start = MPI_Wtime();

    //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    while (!stop)
    {

        if (rank == 0)
        {
            // clear central server's global centroids so we dont keep adding and growing it
            // printf("%d cleared globalcentroids in while loop\n",rank);
            for (int i3 = 0; i3 < clusters; i3++)
            {
                for (int j3 = 0; j3 < INPUTNODES; j3++)
                {
                    globalcentroids[i3][j3] = 0.0;
                }
            }
        }

        MPI_Reduce(&mynewcentroids[0][0], &globalcentroids[0][0], clusters * INPUTNODES, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0)
        {
            int same = 1;

            for (int i = 0; i < CLUSTERS; i++)
            {
                for (int j = 0; j < INPUTNODES; j++)
                {
                    if (fabs(globalcentroids[i][j] - oldglobalcentroids[i][j]) > 1e-6)
                    {
                        same = 0;
                        // printf("the new incorrect ones are %lf in index %d,%d \n",globalcentroids[i][j],i,j);
                        // printf("the old incorrect ones are %lf in index %d,%d \n",oldglobalcentroids[i][j],i,j);
                        break;
                    }
                }
                if (!same)
                    break;
            }

            stop = same;
        }
        MPI_Bcast(&stop, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (stop == 1)
        {
            break;
        }

        if (rank == 0)
        {
            // printf("%d is reassigning oldglobalcentroids in while loop\n", rank);
            for (int i1 = 0; i1 < clusters; i1++)
            {
                for (int j1 = 0; j1 < INPUTNODES; j1++)
                {
                    oldglobalcentroids[i1][j1] = globalcentroids[i1][j1];
                }
            }
            for (int h = 0; h < clusters; h++)
            {
                for (int x = 0; x < INPUTNODES; x++)
                {
                    globalcentroids[h][x] = (globalcentroids[h][x]) / (double)(size - 1);
                }
            }

            // printf("%d reassigned oldglobalcentroids in while loop\n",rank);
        }

        MPI_Bcast(&globalcentroids[0][0], clusters * INPUTNODES, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        for (int i4 = 0; i4 < clusters; i4++)
        {
            for (int j4 = 0; j4 < INPUTNODES; j4++)
            {
                mynewcentroids[i4][j4] = 0.0;
            }
        }

        if (rank != 0)
        {
            serialkmeans(mydata, globalcentroids, mynewcentroids, size);
        }
        if (rank == 0)
        {
            for (int h = 0; h < clusters; h++)
            {
                for (int x = 0; x < INPUTNODES; x++)
                {
                    mynewcentroids[h][x] = 0.0;
                }
            }
        }
count++;
    }
    ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Stop timer after parallel section and print elapsed time
    MPI_Barrier(MPI_COMM_WORLD);
    double parallel_end = MPI_Wtime();
    if (rank == 0)
    {
        printf("Parallel time: %f\n", parallel_end - parallel_start);
	printf("Iterations: %d\n", count);
    }

    // final printing
    if (rank == 0)
    {
        int cluster_to_digit[CLUSTERS];

        // Map clusters to digits
        map_clusters_to_labels(globalcentroids, trainingimages, training_labels,
                               CLUSTERS, cluster_to_digit);

        // Test the model
        test_kmeans(test_images, test_labels, globalcentroids, cluster_to_digit);
    }

    // printf("Rank %d centroid at index 0: %d \n", rank, centroidlists[0][3]);
    // so now everything works u need to to the while loop compare and  calcualte ne clusters and sned them back
    MPI_Finalize();
}
