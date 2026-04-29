#include <iostream>
#include <iomanip>
#include <omp.h>
#include <climits>
#include <cstdlib>
#include <ctime>

using namespace std;

const int ROWS = 50000;
const int COLS = 10000;

int matrix[ROWS][COLS];

void init_matrix();
long long total_sum(int num_threads);
void min_row_sum(int num_threads, int &minRow, long long &minSum);

int main() {

    init_matrix();

    int thread_counts[] = {1, 2, 4, 8};

    for (int t = 0; t < 4; t++) {

        int threads = thread_counts[t];

        cout << "\n=============================\n";
        cout << "Threads: " << threads << endl;
        cout << "=============================\n";

        omp_set_nested(1);

        int row;
        long long minSum;
        long long sum;

        double start = omp_get_wtime();

#pragma omp parallel sections num_threads(2)
        {
#pragma omp section
            {
                sum = total_sum(threads);
            }

#pragma omp section
            {
                min_row_sum(threads, row, minSum);
            }
        }

        double end = omp_get_wtime();

        cout << "\nFINAL RESULTS -> Sum: " << sum
             << " | MinRow: " << row
             << " | MinVal: " << minSum << endl;

        cout << "Total Time = " << fixed << setprecision(5)
             << (end - start) << " sec\n";
    }

    return 0;
}

void init_matrix() {

    srand(time(NULL));

    int minRow = rand() % ROWS;

    cout << "Hidden min row = " << minRow << endl;

    for (int i = 0; i < ROWS; i++)
        for (int j = 0; j < COLS; j++)
            matrix[i][j] = 1;

    for (int j = 0; j < COLS; j++)
        matrix[minRow][j] = -1;
}

long long total_sum(int num_threads) {

    long long sum = 0;

    double t1 = omp_get_wtime();

#pragma omp parallel for reduction(+:sum) num_threads(num_threads) schedule(static)
    for (int i = 0; i < ROWS; i++)
        for (int j = 0; j < COLS; j++)
            sum += matrix[i][j];

    double t2 = omp_get_wtime();

#pragma omp critical(console_print)
    {
        cout << "[Task 1: Sum] Threads: " << num_threads
             << " | Time: " << fixed << setprecision(5) << (t2 - t1)
             << " s | Total: " << sum << endl;
    }

    return sum;
}

void min_row_sum(int num_threads, int &minRow, long long &minSum) {

    minSum = LLONG_MAX;
    minRow = -1;

    double t1 = omp_get_wtime();

#pragma omp parallel num_threads(num_threads)
    {
        long long localMinSum = LLONG_MAX;
        int localMinRow = -1;

#pragma omp for
        for (int i = 0; i < ROWS; i++) {

            long long localSum = 0;

            for (int j = 0; j < COLS; j++)
                localSum += matrix[i][j];

            if (localSum < localMinSum) {
                localMinSum = localSum;
                localMinRow = i;
            }
        }

#pragma omp critical
        {
            if (localMinSum < minSum) {
                minSum = localMinSum;
                minRow = localMinRow;
            }
        }
    }

    double t2 = omp_get_wtime();

#pragma omp critical(console_print)
    {
        cout << "[Task 2: Min] Threads: " << num_threads
             << " | Time: " << fixed << setprecision(5) << (t2 - t1)
             << " s | MinRow: " << minRow
             << " | MinVal: " << minSum << endl;
    }
}
