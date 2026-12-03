AI Lab Problem Statement 46 - PSO-based Image Segmentation (C)

Files:
- pso_image_segmentation.c : complete C implementation
- input.pgm                : small sample grayscale image (ASCII PGM / P2)

What the program does:
- Reads a grayscale P2 PGM image named input.pgm.
- Uses Particle Swarm Optimization (PSO) to find two intensity thresholds.
- Maximizes multi-level Otsu between-class variance.
- Produces three regions labelled 0, 127 and 255.
- Writes segmented.pgm and prints the thresholds and objective value.

Compile (GCC):
    gcc pso_image_segmentation.c -o pso_segmentation -lm

Run:
    ./pso_segmentation

On Windows, use an equivalent GCC/MinGW command and run pso_segmentation.exe.
Keep input.pgm in the same working directory as the executable.

Input note:
The program intentionally supports ASCII PGM (P2) to avoid external image libraries.
Convert a grayscale image to P2 PGM before running it. The sample input.pgm can
be used to test the program immediately.

Design choices (the problem statement does not prescribe these details):
- Two thresholds are used, producing three intensity regions.
- PSO parameters: 30 particles, 100 iterations, w=0.7, c1=c2=1.5.
- A fixed random seed is used so demonstration output is repeatable.
