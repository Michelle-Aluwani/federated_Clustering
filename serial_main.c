#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>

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
    printf("WE ARE IN THE LOAD_MNIST FUNCTION\n");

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

    printf("WE EXITED LOAD_MNIST FUNCTION\n");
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
        dist=sqrt(dist);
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

void serialkmeans(double mydata[][INPUTNODES], double mycentroids[][INPUTNODES], double mynewcentroids[][INPUTNODES], int datacount)
{
    int nums = datacount;
    /* Use heap to avoid a large stack allocation (up to 60000 ints × 10 clusters) */
    int (*centroidlists)[TRAININGIMAGES] = malloc(10 * TRAININGIMAGES * sizeof(int));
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
    free(centroidlists);
}


void rotate90(double *src, double *dst) {
    for (int r = 0; r < IMG_DIM; r++)
        for (int c = 0; c < IMG_DIM; c++)
            dst[c * IMG_DIM + (IMG_DIM - 1 - r)] = src[r * IMG_DIM + c];
}

void apply_rotation(double data[][INPUTNODES], int n, int times) {
    double tmp[INPUTNODES];
    times = times % 4;
    for (int i = 0; i < n; i++)
        for (int t = 0; t < times; t++) {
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
            if (cluster_to_digit_map[i] != -1) continue;

            for (int j = 0; j < OUTPUT_NODES; j++)
            {
                // Skip if this digit is already assigned
                if (digit_assigned[j]) continue;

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
                   
                   // printf("Cluster %d is forced to digit %d (with 0 votes)\n", i, j);
                    break;
                }
            }
        }
    }
}


// Simple test function for K-means clustering
void test_kmeans(double test_data[NUM_TEST_IMAGES][INPUTNODES], int *test_labels_array,double centroids[CLUSTERS][INPUTNODES], int *cluster_to_digit_map)
{
    correct_predictions = 0;
    total_predictions = NUM_TEST_IMAGES;

//    printf("\n=== TESTING K-MEANS CLUSTERING ===\n");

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
    //serial implementation
        //double myserialcentroids[CLUSTERS][INPUTNODES];
        double serialcentroids[CLUSTERS][INPUTNODES];
        double oldserialcentroids[CLUSTERS][INPUTNODES];
        
        trainingimages = malloc(TRAININGIMAGES * sizeof(*trainingimages));
        test_images = malloc(NUM_TEST_IMAGES * sizeof(*test_images));
        training_labels = malloc(TRAININGIMAGES * sizeof(int));
        test_labels = malloc(NUM_TEST_IMAGES * sizeof(int));
        load_mnist();
        // Initialize arrays to zero
for (int i4 = 0; i4 < clusters; i4++)
{
    for (int j4 = 0; j4 < INPUTNODES; j4++)
    {
        //myserialcentroids[i4][j4] = 0.0;
        serialcentroids[i4][j4] = 0.0;
        oldserialcentroids[i4][j4] = 0.0;
    }
}
        // allocate temporary centroids
        for (int i = 0; i < clusters; i++)
        {
            for (int j = 0; j < INPUTNODES; j++)
            {
                serialcentroids[i][j] = trainingimages[i][j];
                
            }
        }

        int sstop = 0;
        int iteration = 0;
       // printf("STARTING SERIAL KMEANS\n");
        clock_t start = clock();
 while (!sstop){

            //save current centroids as old 
            for (int i1 = 0; i1 < CLUSTERS; i1++)
                for (int j1 = 0; j1 < INPUTNODES; j1++)
                    oldserialcentroids[i1][j1] = serialcentroids[i1][j1];

            //  clear current centroids ready to receive new values 
            for (int i2 = 0; i2 < CLUSTERS; i2++)
                for (int j2 = 0; j2 < INPUTNODES; j2++)
                    serialcentroids[i2][j2] = 0.0;

            // run k-means to produce fresh centroids 
            serialkmeans(trainingimages, oldserialcentroids, serialcentroids, TRAININGIMAGES);
            iteration++;
         

            // check convergence on the fresh result 
            int ssame = 1;
            for (int i = 0; i < CLUSTERS; i++)
            {
                for (int j = 0; j < INPUTNODES; j++)
                {
                    if (fabs(serialcentroids[i][j] - oldserialcentroids[i][j]) > 1e-6)
                    {
                        ssame = 0;
                        break;
                    }
                }
                if (!ssame) break;
            }
            sstop = ssame;
        }
clock_t end = clock();
      /*  for (int i = 0; i < clusters; i++)
        {
            double sum = 0;
            for (int j = 0; j < INPUTNODES; j++)
            {
                sum += serialcentroids[i][j];
            }
            printf("centroid %d sum = %f\n", i, sum);
        }
*/
         int cluster_to_digit[CLUSTERS];

    // Map clusters to digits
            map_clusters_to_labels(serialcentroids, trainingimages, training_labels,
                                CLUSTERS, cluster_to_digit);

            // Test the model
            test_kmeans(test_images, test_labels, serialcentroids, cluster_to_digit);
             double serial_time = (double)(end - start) / CLOCKS_PER_SEC;
            printf("Serial K-means Time: %.2f seconds\n", serial_time);
	    printf("Iterations: %d\n", iteration);   
    }
