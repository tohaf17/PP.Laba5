#include <iostream>
#include <vector>
#include <climits>
#include <omp.h>

using namespace std;

const int ROWS = 12000;
const int COLS = 12000;

void init_matrix(vector<vector<int>>& matrix) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            matrix[i][j] = i + j;
        }
    }
    matrix[10][0] = -2000000;
}

void calculate_total_sum(const vector<vector<int>>& matrix, int num_threads) {
    long long total_sum = 0;
    double t1 = omp_get_wtime();

#pragma omp parallel for reduction(+:total_sum) num_threads(num_threads)
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            total_sum += (long long)matrix[i][j];
        }
    }

    double t2 = omp_get_wtime();
    printf("[Sum Task] Threads: %2d | Result: %15lld | Time: %f sec\n", num_threads, total_sum, t2 - t1);
}

void find_min_row_sum(const vector<vector<int>>& matrix, int num_threads) {
    long long min_sum = LLONG_MAX;
    int min_row_index = -1;
    double t1 = omp_get_wtime();

#pragma omp parallel num_threads(num_threads)
    {
#pragma omp for
        for (int i = 0; i < ROWS; i++) {
            long long current_row_sum = 0;
            for (int j = 0; j < COLS; j++) {
                current_row_sum += (long long)matrix[i][j];
            }
            if (current_row_sum < min_sum) {
#pragma omp critical
                {
                    if (current_row_sum < min_sum) {
                        min_sum = current_row_sum;
                        min_row_index = i;
                    }
                }
            }
        }
    }

    double t2 = omp_get_wtime();
    printf("[Min Task] Threads: %2d | Row: %5d | Sum: %10lld | Time: %f sec\n", num_threads, min_row_index, min_sum, t2 - t1);
}

int main() {
    vector<vector<int>> matrix(ROWS, vector<int>(COLS));
    init_matrix(matrix);

    omp_set_nested(1);
    int threads_variants[] = { 1,2, 4, 8 };

    for (int n : threads_variants) {
        cout << "\n=== RUNNING TEST: " << n << " threads per task ===" << endl;

        double start_total = omp_get_wtime();

#pragma omp parallel sections
        {
#pragma omp section
            {
                calculate_total_sum(matrix, n);
            }
#pragma omp section
            {
                find_min_row_sum(matrix, n);
            }
        }

        double end_total = omp_get_wtime();
        printf(">>> Final time for %d threads: %f seconds\n", n, end_total - start_total);
    }

    return 0;
}