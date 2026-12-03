#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>

#define PARTICLES 30
#define ITERATIONS 100
#define DIM 2                 /* two thresholds -> three intensity regions */
#define MAX_GRAY 255
#define W 0.7
#define C1 1.5
#define C2 1.5
#define VMAX 50.0

typedef struct {
    double x[DIM];
    double v[DIM];
    double pbest[DIM];
    double fitness;
    double pbest_fitness;
} Particle;

static double rand01(void) {
    return (double)rand() / (double)RAND_MAX;
}

/* Read one token from an ASCII PGM (P2) file; supports # comments. */
static int read_token(FILE *fp, char *buf, int size) {
    int ch, i = 0;
    do {
        ch = fgetc(fp);
        if (ch == EOF) return 0;
        if (ch == '#') {
            while ((ch = fgetc(fp)) != '\n' && ch != EOF) { }
        }
    } while (isspace((unsigned char)ch));

    while (ch != EOF && !isspace((unsigned char)ch) && ch != '#') {
        if (i < size - 1) buf[i++] = (char)ch;
        ch = fgetc(fp);
    }
    if (ch == '#') {
        while ((ch = fgetc(fp)) != '\n' && ch != EOF) { }
    }
    buf[i] = '\0';
    return 1;
}

static int read_pgm(const char *filename, unsigned char **pixels,
                    int *width, int *height, int *maxval) {
    FILE *fp = fopen(filename, "r");
    char tok[64];
    long count;
    if (!fp) {
        printf("Error: cannot open %s\n", filename);
        return 0;
    }
    if (!read_token(fp, tok, sizeof(tok)) || strcmp(tok, "P2") != 0) {
        printf("Error: input must be an ASCII PGM file (P2).\n");
        fclose(fp);
        return 0;
    }
    if (!read_token(fp, tok, sizeof(tok))) { fclose(fp); return 0; }
    *width = atoi(tok);
    if (!read_token(fp, tok, sizeof(tok))) { fclose(fp); return 0; }
    *height = atoi(tok);
    if (!read_token(fp, tok, sizeof(tok))) { fclose(fp); return 0; }
    *maxval = atoi(tok);

    if (*width <= 0 || *height <= 0 || *maxval <= 0 || *maxval > 65535) {
        printf("Error: invalid PGM dimensions or maximum intensity.\n");
        fclose(fp);
        return 0;
    }
    count = (long)(*width) * (long)(*height);
    if (count > 100000000L) {
        printf("Error: image is too large for this program.\n");
        fclose(fp);
        return 0;
    }
    *pixels = (unsigned char *)malloc((size_t)count);
    if (!*pixels) {
        printf("Error: memory allocation failed.\n");
        fclose(fp);
        return 0;
    }

    for (long i = 0; i < count; i++) {
        int value;
        if (!read_token(fp, tok, sizeof(tok))) {
            printf("Error: not enough pixel values in PGM file.\n");
            free(*pixels); *pixels = NULL; fclose(fp); return 0;
        }
        value = atoi(tok);
        if (value < 0 || value > *maxval) {
            printf("Error: pixel intensity out of range.\n");
            free(*pixels); *pixels = NULL; fclose(fp); return 0;
        }
        (*pixels)[i] = (unsigned char)lround((double)value * 255.0 / *maxval);
    }
    fclose(fp);
    return 1;
}

static int write_pgm(const char *filename, const unsigned char *pixels,
                     int width, int height) {
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        printf("Error: cannot create %s\n", filename);
        return 0;
    }
    fprintf(fp, "P2\n%d %d\n255\n", width, height);
    for (long i = 0; i < (long)width * height; i++) {
        fprintf(fp, "%d ", pixels[i]);
        if ((i + 1) % width == 0) fprintf(fp, "\n");
    }
    fclose(fp);
    return 1;
}

static void sort_and_clamp(double x[DIM]) {
    if (x[0] < 1.0) x[0] = 1.0;
    if (x[0] > 254.0) x[0] = 254.0;
    if (x[1] < 1.0) x[1] = 1.0;
    if (x[1] > 254.0) x[1] = 254.0;
    if (x[0] > x[1]) {
        double temp = x[0]; x[0] = x[1]; x[1] = temp;
    }
}

static void get_integer_thresholds(const double x[DIM], int *t1, int *t2) {
    *t1 = (int)lround(x[0]);
    *t2 = (int)lround(x[1]);
    if (*t1 < 1) *t1 = 1;
    if (*t2 > 254) *t2 = 254;
    if (*t1 >= *t2) {
        if (*t1 < 254) *t2 = *t1 + 1;
        else { *t1 = 253; *t2 = 254; }
    }
}

/* Multi-level Otsu objective: maximize between-class variance. */
static double otsu_fitness(const int hist[256], int total,
                           const double x[DIM]) {
    int t1, t2;
    long n[3] = {0, 0, 0};
    double sum[3] = {0.0, 0.0, 0.0};
    double total_sum = 0.0, mean_total, score = 0.0;
    get_integer_thresholds(x, &t1, &t2);

    for (int g = 0; g <= MAX_GRAY; g++) {
        total_sum += (double)g * hist[g];
        if (g <= t1) { n[0] += hist[g]; sum[0] += (double)g * hist[g]; }
        else if (g <= t2) { n[1] += hist[g]; sum[1] += (double)g * hist[g]; }
        else { n[2] += hist[g]; sum[2] += (double)g * hist[g]; }
    }
    if (n[0] == 0 || n[1] == 0 || n[2] == 0) return 0.0;
    mean_total = total_sum / total;
    for (int k = 0; k < 3; k++) {
        double mean_class = sum[k] / n[k];
        double weight = (double)n[k] / total;
        score += weight * (mean_class - mean_total) * (mean_class - mean_total);
    }
    return score;
}

int main(void) {
    unsigned char *image = NULL, *segmented = NULL;
    int width, height, maxval;
    int hist[256] = {0};
    long total;
    Particle swarm[PARTICLES];
    double gbest[DIM], gbest_fitness = -1.0;
    int best_t1, best_t2;

    srand(42); /* fixed seed gives repeatable lab output */

    if (!read_pgm("input.pgm", &image, &width, &height, &maxval)) {
        printf("Place an ASCII PGM image named input.pgm in the program folder.\n");
        return 1;
    }
    total = (long)width * height;
    segmented = (unsigned char *)malloc((size_t)total);
    if (!segmented) {
        printf("Error: memory allocation failed.\n");
        free(image);
        return 1;
    }
    for (long i = 0; i < total; i++) hist[image[i]]++;

    /* Initialize particles, velocities, personal best and global best. */
    for (int i = 0; i < PARTICLES; i++) {
        for (int d = 0; d < DIM; d++) {
            swarm[i].x[d] = 1.0 + rand01() * 253.0;
            swarm[i].v[d] = -5.0 + rand01() * 10.0;
        }
        sort_and_clamp(swarm[i].x);
        swarm[i].fitness = otsu_fitness(hist, (int)total, swarm[i].x);
        memcpy(swarm[i].pbest, swarm[i].x, sizeof(swarm[i].x));
        swarm[i].pbest_fitness = swarm[i].fitness;
        if (swarm[i].fitness > gbest_fitness) {
            gbest_fitness = swarm[i].fitness;
            memcpy(gbest, swarm[i].x, sizeof(gbest));
        }
    }

    /* Main PSO loop. */
    for (int iter = 0; iter < ITERATIONS; iter++) {
        for (int i = 0; i < PARTICLES; i++) {
            for (int d = 0; d < DIM; d++) {
                double r1 = rand01(), r2 = rand01();
                swarm[i].v[d] = W * swarm[i].v[d]
                    + C1 * r1 * (swarm[i].pbest[d] - swarm[i].x[d])
                    + C2 * r2 * (gbest[d] - swarm[i].x[d]);
                if (swarm[i].v[d] > VMAX) swarm[i].v[d] = VMAX;
                if (swarm[i].v[d] < -VMAX) swarm[i].v[d] = -VMAX;
                swarm[i].x[d] += swarm[i].v[d];
            }
            sort_and_clamp(swarm[i].x);
            swarm[i].fitness = otsu_fitness(hist, (int)total, swarm[i].x);

            if (swarm[i].fitness > swarm[i].pbest_fitness) {
                swarm[i].pbest_fitness = swarm[i].fitness;
                memcpy(swarm[i].pbest, swarm[i].x, sizeof(swarm[i].x));
            }
            if (swarm[i].fitness > gbest_fitness) {
                gbest_fitness = swarm[i].fitness;
                memcpy(gbest, swarm[i].x, sizeof(gbest));
            }
        }
    }

    get_integer_thresholds(gbest, &best_t1, &best_t2);
    for (long i = 0; i < total; i++) {
        if (image[i] <= best_t1) segmented[i] = 0;
        else if (image[i] <= best_t2) segmented[i] = 127;
        else segmented[i] = 255;
    }

    if (write_pgm("segmented.pgm", segmented, width, height)) {
        printf("\nPSO-based image segmentation completed.\n");
        printf("Image size: %d x %d pixels\n", width, height);
        printf("Optimal thresholds: T1 = %d, T2 = %d\n", best_t1, best_t2);
        printf("Otsu between-class variance: %.4f\n", gbest_fitness);
        printf("Original image : input.pgm\n");
        printf("Segmented image: segmented.pgm\n");
        printf("Segment labels : 0 (dark), 127 (middle), 255 (bright)\n");
    }

    free(image);
    free(segmented);
    return 0;
}
