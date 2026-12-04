#include <stdio.h>
#include <stdlib.h>

#define N 6
#define P 10
#define ITER 50

/* Sample 6x6 grayscale image: each value is a pixel intensity (0-255). */
int img[N][N] = {
    {20, 22, 25, 28, 30, 35},
    {18, 23, 27, 31, 34, 38},
    {75, 80, 84, 88, 92, 96},
    {78, 82, 86, 90, 94, 99},
    {160, 165, 170, 180, 190, 200},
    {155, 168, 175, 185, 195, 210}
};

/* Otsu fitness: maximize between-class variance for 3 regions. */
double fitness(int t1, int t2) {
    int count[3] = {0}, sum[3] = {0}, total = 0;
    double mean, score = 0;

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            int p = img[i][j], k = (p <= t1) ? 0 : (p <= t2) ? 1 : 2;
            count[k]++;
            sum[k] += p;
            total += p;
        }

    if (!count[0] || !count[1] || !count[2]) return -1;
    mean = (double)total / (N * N);

    for (int k = 0; k < 3; k++) {
        double w = (double)count[k] / (N * N);
        double m = (double)sum[k] / count[k];
        score += w * (m - mean) * (m - mean);
    }
    return score;
}

void fix(double x[]) {
    if (x[0] < 0) x[0] = 0;
    if (x[0] > 255) x[0] = 255;
    if (x[1] < 0) x[1] = 0;
    if (x[1] > 255) x[1] = 255;
    if (x[0] > x[1]) {
        double temp = x[0]; x[0] = x[1]; x[1] = temp;
    }
}

int main(void) {
    double x[P][2], v[P][2], pb[P][2], pf[P], gb[2], gf = -1;
    int t1, t2;
    srand(1);

    /* Initialize particles, velocities, pBest and gBest. */
    for (int i = 0; i < P; i++) {
        for (int d = 0; d < 2; d++) {
            x[i][d] = rand() % 256;
            v[i][d] = rand() % 11 - 5;
        }
        fix(x[i]);
        pf[i] = fitness((int)x[i][0], (int)x[i][1]);
        pb[i][0] = x[i][0]; pb[i][1] = x[i][1];
        if (pf[i] > gf) {
            gf = pf[i]; gb[0] = x[i][0]; gb[1] = x[i][1];
        }
    }

    /* PSO: update velocity, position, pBest and gBest. */
    for (int it = 0; it < ITER; it++)
        for (int i = 0; i < P; i++) {
            for (int d = 0; d < 2; d++) {
                double r1 = (double)rand() / RAND_MAX;
                double r2 = (double)rand() / RAND_MAX;
                v[i][d] = 0.7 * v[i][d]
                    + 1.5 * r1 * (pb[i][d] - x[i][d])
                    + 1.5 * r2 * (gb[d] - x[i][d]);
                x[i][d] += v[i][d];
            }
            fix(x[i]);
            double f = fitness((int)x[i][0], (int)x[i][1]);
            if (f > pf[i]) {
                pf[i] = f; pb[i][0] = x[i][0]; pb[i][1] = x[i][1];
            }
            if (f > gf) {
                gf = f; gb[0] = x[i][0]; gb[1] = x[i][1];
            }
        }

    t1 = (int)gb[0]; t2 = (int)gb[1];
    printf("Original image:\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) printf("%3d ", img[i][j]);
        printf("\n");
    }

    printf("\nOptimal thresholds: T1 = %d, T2 = %d\n", t1, t2);
    printf("\n");
    printf("Segmented image (0, 127, 255):\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int p = img[i][j];
            int out = (p <= t1) ? 0 : (p <= t2) ? 127 : 255;
            printf("%3d ", out);
        }
        printf("\n");
    }
    printf("\n");
    printf("Otsu fitness = %.2f\n", gf);
    return 0;
}
